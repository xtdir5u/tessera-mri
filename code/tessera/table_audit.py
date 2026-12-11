from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .persistence import write_json
from .regimes import ErrorLaw, SpanLaw, context_exponent, trend


@dataclass(frozen=True)
class CellCheck:
    source: str
    question: str
    difference: float
    computed: float
    printed: float
    absolute_tolerance: float
    criterion: str


def compare(
    source: str,
    question: str,
    measured: float,
    printed: float,
    tolerance: float,
    upper_limit: bool = False,
) -> CellCheck:
    difference = measured - printed
    return CellCheck(
        source,
        question,
        float(difference),
        float(measured),
        float(printed),
        tolerance,
        "at_most" if upper_limit else "equal",
    )


def accrual_cells(paper: dict[str, Any]) -> list[CellCheck]:
    t1 = paper["table_1"]
    counts = np.asarray(t1["patterns"])
    codes = np.asarray(paper["pattern_order"])
    by_site = np.asarray(paper["supplement_14"]["counts"])
    columns = by_site.sum(axis=0)
    result = [
        compare("Table 1", "patient partition", t1["development"] + t1["test"], t1["patients"], 0),
        compare(
            "Table 2",
            "presurgical holdout partition",
            t1["complete_test"] + t1["incomplete_test"],
            t1["test"],
            0,
        ),
        compare("Table 1c", "all acquired examinations", counts.sum(), t1["examinations"], 0),
    ]
    for k, name in enumerate(("DCE", "ADC", "T2")):
        absent = counts[(codes & (1 << k)) == 0].sum()
        result.append(compare("Table 1c,d", f"{name} absent", absent, t1["absent"][k], 0))
    for i, code in enumerate(codes):
        result.append(
            compare(
                "Table 1c and Supplementary Table 14",
                f"pattern {code} pooled count",
                columns[i],
                counts[i],
                0,
            )
        )
    for i, total in enumerate(by_site.sum(axis=1)):
        result.append(
            compare(
                "Supplementary Table 14",
                f"site row {i+1}",
                total,
                paper["supplement_14"]["site_totals"][i],
                0,
            )
        )
    return result


def trajectory_cells(paper: dict[str, Any]) -> list[CellCheck]:
    t3, t4 = paper["table_3"], paper["table_4"]
    t5 = paper["table_5"]
    return [
        compare(
            "Table 3b",
            "temporal strata cover holdout",
            t3["three_visits"] + sum(t3["two_visits"]),
            paper["table_1"]["test"],
            0,
        ),
        compare(
            "Table 4a", "eligible trajectory band counts", sum(t4["band_sizes"]), t4["eligible"], 0
        ),
        compare(
            "Tables 3b and 4a",
            "three-visit eligibility cannot exceed observed three-visit count",
            t4["eligible"],
            t3["three_visits"],
            0,
            True,
        ),
        compare(
            "Table 5a,b",
            "displayed discrimination at identical context size",
            t5["panel_b_k32"],
            t5["panel_a_k32"],
            0,
        ),
    ]


def operating_cells(paper: dict[str, Any]) -> list[CellCheck]:
    monthly = paper["supplement_8"]
    scored = np.asarray(monthly["scored_by_site"]).sum(axis=1)
    flags = np.asarray(monthly["flags"])
    result = []
    for i, (name, window) in enumerate((("silent", slice(0, 6)), ("open", slice(6, 9)))):
        result.append(
            compare(
                "Table 6 and Supplementary Table 8",
                f"{name} scored volume",
                scored[window].sum(),
                paper["table_6"]["scored"][i],
                0,
            )
        )
        result.append(
            compare(
                "Table 6 and Supplementary Table 8",
                f"{name} flags",
                flags[window].sum(),
                paper["table_6"]["flags"][i],
                0,
            )
        )
    return result


def analytical_cells(paper: dict[str, Any]) -> list[CellCheck]:
    appendix = paper["appendix"]
    model = SpanLaw(appendix["probability_amplitude"], appendix["rate"])
    bound = ErrorLaw(model, appendix["regime_scale"], np.sqrt(32) * appendix["context_term"])
    rho = bound.drift_budget(appendix["tolerated"], appendix["months"], 32)
    span = model.at(appendix["months"])
    mm = SpanLaw(appendix["span_amplitude_mm"], appendix["rate"])
    reference = paper["table_3"]
    deviations = [abs(mm.at(t) - v) for t, v in zip(reference["span_months"], reference["mae_mm"])]
    context = paper["table_5"]
    fit = context_exponent(context["k"], context["excess"])
    result = [
        compare(
            "Appendix, Corollary 2",
            "displayed probability span term",
            span,
            appendix["reported_span_term"],
            0.00005,
        ),
        compare(
            "Appendix, Corollary 2",
            "drift budget from displayed constants",
            rho,
            appendix["reported_threshold"],
            0.0005,
        ),
        compare(
            "Figure 4a and Table 3b",
            "maximum absolute residual using displayed fit",
            max(deviations),
            0.25,
            0.005,
            True,
        ),
        compare(
            "Figure 4c and Table 5b",
            "log-log OLS slope from displayed excesses",
            fit.slope,
            -0.51,
            0.005,
        ),
    ]
    regime = paper["supplement_15"]
    for i, arm in enumerate(("adapted", "pooled")):
        slope = trend(regime["rho"], regime[arm]).slope
        result.append(
            compare(
                "Supplementary Table 15",
                f"{arm} slope from displayed cluster deficits",
                slope,
                regime["slopes"][i],
                0.005,
            )
        )
    return result


def audit_tables(source: Path) -> list[CellCheck]:
    data = json.loads(source.read_text(encoding="utf8"))
    return [
        *accrual_cells(data),
        *trajectory_cells(data),
        *operating_cells(data),
        *analytical_cells(data),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(prog="tessera-table-audit")
    parser.add_argument("published_cells", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, [asdict(row) for row in audit_tables(args.published_cells)])


if __name__ == "__main__":
    main()
