from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from .records import Course


def image_digest(path: Path) -> str:
    with path.open("rb") as image:
        return hashlib.file_digest(image, "sha256").hexdigest()


def image_digests(courses: Iterable[Course]) -> dict[Path, str]:
    found: dict[Path, str] = {}
    for course in courses:
        for _, scan in course.acquired():
            if scan.volume not in found:
                found[scan.volume] = image_digest(scan.volume)
    return found


def course_digest(course: Course, images: dict[Path, str]) -> str:
    visits = []
    for visit in course.visits:
        measured = []
        for scan in visit.scans:
            scanner = scan.scanner
            measured.append(
                [
                    int(scan.kind),
                    scanner.site,
                    scanner.vendor,
                    scanner.protocol,
                    scanner.tesla,
                    scanner.thickness,
                    scanner.dose,
                    images[scan.volume],
                ]
            )
        visits.append([int(visit.kind), visit.day, measured])
    endpoints = course.endpoints
    values = [
        course.key,
        course.site,
        endpoints.pcr,
        endpoints.baseline_mm,
        endpoints.residual_mm,
        visits,
    ]
    serial = json.dumps(values, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(serial.encode("ascii")).hexdigest()


def split_fingerprint(courses: Sequence[Course], partitions: Sequence[Sequence[int]]) -> str:
    images = image_digests(courses)
    by_key = {c.key: course_digest(c, images) for c in courses}
    digest = hashlib.sha256()
    for part, keys in enumerate(partitions):
        digest.update(part.to_bytes(8, "big"))
        digest.update(len(keys).to_bytes(8, "big"))
        for code in sorted(keys):
            digest.update(bytes.fromhex(by_key[code]))
    return digest.hexdigest()


def check_external_images(internal: Sequence[Course], external: Sequence[Course]) -> None:
    development = image_digests(internal)
    target = image_digests(external)
    if development.keys() & target.keys():
        raise ValueError("Same source file occurs in both cohorts")
    if set(development.values()) & set(target.values()):
        raise ValueError("External image bytes duplicate a development acquisition")
