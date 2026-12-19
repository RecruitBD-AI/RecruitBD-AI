"""Local-only agreement checks for paired private line-range annotations.

Input JSON uses probe_context's case fields (line_count, ranges, starts) and
adds a digest of the ordered extracted lines as ``digest``.
"""

import argparse
import json
from pathlib import Path

from .context_pilot import SECTIONS
from .layout import text_digest


def blank_case(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("No extracted lines")
    return {"digest": text_digest(lines), "line_count": len(lines), "ranges": [], "starts": []}


def validate_case(case):
    if not isinstance(case, dict):
        raise ValueError("Annotation must be an object")
    count = case.get("line_count")
    digest = case.get("digest")
    ranges = case.get("ranges")
    starts = case.get("starts")
    if type(count) is not int or count < 0:
        raise ValueError("Invalid line_count")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid text digest")
    if not isinstance(ranges, list) or not isinstance(starts, list):
        raise ValueError("ranges and starts must be lists")
    labels = {}
    for row in ranges:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError("Invalid section range")
        section, start, end = row
        if section not in SECTIONS or type(start) is not int or type(end) is not int or not 0 <= start < end <= count:
            raise ValueError("Invalid section range")
        for index in range(start, end):
            if index in labels:
                raise ValueError("Overlapping ranges")
            labels[index] = section
    if any(type(i) is not int or i not in labels for i in starts) or len(set(starts)) != len(starts):
        raise ValueError("Entry starts must be unique and in scored regions")
    return labels, set(starts)


def compare_annotations(first, second):
    a_labels, a_starts = validate_case(first)
    b_labels, b_starts = validate_case(second)
    if first["line_count"] != second["line_count"] or first["digest"] != second["digest"]:
        raise ValueError("Annotations do not refer to identical extracted lines")
    a_scope, b_scope = set(a_labels), set(b_labels)
    common = a_scope & b_scope
    section_matches = sum(a_labels[i] == b_labels[i] for i in common)
    boundaries_a, boundaries_b = a_starts & common, b_starts & common
    return {
        "line_count": first["line_count"],
        "annotator_a_only_lines": len(a_scope - b_scope),
        "annotator_b_only_lines": len(b_scope - a_scope),
        "common_lines": len(common),
        "section_agreement": {
            "matches": section_matches,
            "common_lines": len(common),
            "rate": round(section_matches / len(common), 4) if common else None,
        },
        "entry_boundary_agreement": {
            "matches": len(boundaries_a & boundaries_b),
            "a_boundaries_on_common_scope": len(boundaries_a),
            "b_boundaries_on_common_scope": len(boundaries_b),
            "common_boundaries": len(boundaries_a & boundaries_b),
            "rate": (
                round(len(boundaries_a & boundaries_b) / len(boundaries_a | boundaries_b), 4)
                if boundaries_a | boundaries_b
                else None
            ),
        },
    }


def compare_files(path_a, path_b):
    return compare_annotations(
        json.loads(Path(path_a).read_text(encoding="utf-8")),
        json.loads(Path(path_b).read_text(encoding="utf-8")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_a", type=Path, nargs="?")
    parser.add_argument("annotation_b", type=Path, nargs="?")
    parser.add_argument("--template", type=Path, metavar="PDF")
    args = parser.parse_args()
    if args.template:
        from backend.extraction import extract_text

        if args.annotation_a or args.annotation_b:
            parser.error("Use --template separately from annotation comparison")
        print(json.dumps(blank_case(extract_text(args.template, "pdf", 20, 30000))))
        return
    if not args.annotation_a or not args.annotation_b:
        parser.error("Provide both annotation files")
    print(json.dumps(compare_files(args.annotation_a, args.annotation_b), sort_keys=True))


if __name__ == "__main__":
    main()
