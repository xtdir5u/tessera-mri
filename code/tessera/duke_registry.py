from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import duckdb
from openpyxl import load_workbook

COLLECTION = "duke_breast_cancer_mri"
DOI = "10.7937/tcia.e3sv-re93"
CLINICAL_TABLE = "bigquery-public-data.idc_v25_clinical." + COLLECTION + "_clinical"
T_STAGE = "pathologic_response_to_neoadjuvant_therapy_pathologic_response_to_neoadjuvant_therapy_pathologic_stage_t_following_neoadjuvant_therapy"
N_STAGE = "pathologic_response_to_neoadjuvant_therapy_pathologic_response_to_neoadjuvant_therapy__pathologic_stage_n_following_neoadjuvant_therapy_"
CHEMO = "chemotherapy_neoadjuvant_chemotherapy"
SURGERY = "surgery_surgery"
FIELDS = ("dicom_patient_id", CHEMO, SURGERY, T_STAGE, N_STAGE)
EXPECTED_CODES = {
    CHEMO: {"0": "no", "1": "yes"},
    SURGERY: {"0": "no", "1": "yes"},
    T_STAGE: {
        "-1": "tx",
        "0": "t0",
        "1": "t1",
        "2": "t2",
        "3": "t3",
        "4": "t4",
        "5": "tis (dcis)",
        "NA": "not applicable",
    },
    N_STAGE: {"-1": "nx", "0": "n0", "1": "n1", "2": "n2", "3": "n3", "NA": "not applicable"},
}


def link_key(patient: str, study: str) -> str:
    return hashlib.sha256((COLLECTION + "|" + patient + "|" + study).encode("utf8")).hexdigest()


def code(value: object) -> str:
    return "NA" if value is None else str(value).strip()


def normal_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def clinical_workbook(path: Path) -> list[tuple[object, ...]]:
    labels = (
        "Patient ID",
        "Neoadjuvant Chemotherapy",
        "Surgery",
        "Pathologic response to neoadjuvant therapy: Pathologic stage (T) following neoadjuvant therapy",
        "Pathologic response to neoadjuvant therapy: Pathologic stage (N) following neoadjuvant therapy",
    )
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(workbook["Data"].values)
        next(rows)
        headers = [normal_header(v) for v in next(rows)]
        indices = []
        for name in labels:
            key = normal_header(name)
            if headers.count(key) != 1:
                raise ValueError("Ambiguous or missing Duke clinical workbook header: " + name)
            indices.append(headers.index(key))
        next(rows)
        return [
            tuple(row[i] for i in indices)
            for row in rows
            if any(row[i] is not None for i in indices)
        ]
    finally:
        workbook.close()


def check_dictionary(connection: duckdb.DuckDBPyConnection, path: Path) -> None:
    result = connection.execute(
        'SELECT "column", "values" FROM read_parquet(?) WHERE collection_id=? AND table_name=?',
        [str(path), COLLECTION, CLINICAL_TABLE],
    )
    actual = {
        key: {
            code(item["option_code"]): str(item["option_description"]).strip().casefold()
            for item in values
        }
        for key, values in result.fetchall()
        if key in EXPECTED_CODES
    }
    if actual != EXPECTED_CODES:
        raise ValueError(
            "Duke pathology or treatment dictionary differs from the supported release"
        )


@dataclass(frozen=True)
class DukeCase:
    patient: str
    chemo: str
    surgery: str
    yp_t: str
    yp_n: str

    @property
    def status(self) -> str:
        if self.chemo != "1":
            return (
                "chemotherapy_unconfirmed" if self.chemo == "NA" else "no_neoadjuvant_chemotherapy"
            )
        if self.surgery != "1":
            return "surgery_unconfirmed"
        if self.yp_t in {"1", "2", "3", "4"} or self.yp_n in {"1", "2", "3"}:
            return "residual_invasive_or_nodal_disease"
        if self.yp_t in {"0", "5"} and self.yp_n == "0":
            return "pathological_complete_response"
        return "pathology_indeterminate"

    @property
    def pcr(self) -> bool | None:
        if self.status == "pathological_complete_response":
            return True
        if self.status == "residual_invasive_or_nodal_disease":
            return False
        return None


@dataclass(frozen=True)
class DukeSeries:
    patient: str
    study: str
    series: str
    instances: int


@dataclass(frozen=True)
class Registry:
    cases: dict[str, DukeCase]
    mr: dict[str, DukeSeries]
    native_segmentations: int

    @classmethod
    def load(cls, clinical: Path, dictionary: Path, index: Path) -> Registry:
        cases = {}
        images = {}
        segmentations = 0
        with duckdb.connect() as connection:
            check_dictionary(connection, dictionary)
            selected = ", ".join(FIELDS)
            clinical_rows = (
                clinical_workbook(clinical)
                if clinical.suffix.lower() == ".xlsx"
                else connection.execute(
                    "SELECT " + selected + " FROM read_parquet(?)", [str(clinical)]
                ).fetchall()
            )
            for patient, *raw in clinical_rows:
                if not isinstance(patient, str) or not patient or patient in cases:
                    raise ValueError("Missing or duplicated Duke clinical subject key")
                chemo, surgery, t, n = [code(value) for value in raw]
                for field, value in zip(FIELDS[1:], (chemo, surgery, t, n), strict=True):
                    if value != "NA" and value not in EXPECTED_CODES[field]:
                        raise ValueError("Unexpected Duke clinical code in " + field)
                cases[patient] = DukeCase(patient, chemo, surgery, t, n)
            rows = connection.execute(
                "SELECT PatientID, StudyInstanceUID, SeriesInstanceUID, Modality, instanceCount "
                "FROM read_parquet(?) WHERE collection_id=? AND lower(source_DOI)=?",
                [str(index), COLLECTION, DOI],
            ).fetchall()
            seen = set()
            for patient, study, series, kind, instances in rows:
                if not all((patient, study, series)) or series in seen or int(instances) < 1:
                    raise ValueError("Invalid series identity in Duke release index")
                seen.add(series)
                if kind == "MR":
                    images[series] = DukeSeries(patient, study, series, int(instances))
                elif kind == "SEG":
                    segmentations += 1
        if not cases or not images:
            raise ValueError("No Duke clinical rows or original MR series found")
        return cls(cases, images, segmentations)

    def counts(self) -> dict[str, object]:
        by_patient: dict[str, set[str]] = defaultdict(set)
        for mr in self.mr.values():
            by_patient[mr.patient].add(mr.study)
        joined = self.cases.keys() & by_patient.keys()
        flow = Counter(self.cases[key].status for key in joined)
        return {
            "clinical_records": len(self.cases),
            "mr_subjects": len(by_patient),
            "mr_studies": len({v.study for v in self.mr.values()}),
            "mr_series": len(self.mr),
            "mr_instances": sum(v.instances for v in self.mr.values()),
            "original_seg_series": self.native_segmentations,
            "matched_subjects": len(joined),
            "clinical_only": len(self.cases) - len(joined),
            "mr_only": len(by_patient) - len(joined),
            "multiple_mr_studies": sum(len(v) > 1 for v in by_patient.values()),
            "matched_chemotherapy_confirmed": sum(self.cases[k].chemo == "1" for k in joined),
            "pcr_evaluable": sum(self.cases[k].pcr is not None for k in joined),
            "mutually_exclusive_status": dict(sorted(flow.items())),
        }
