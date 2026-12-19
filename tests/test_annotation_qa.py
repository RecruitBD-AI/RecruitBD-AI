import pytest

from ml.train_parser.annotation_qa import blank_case, compare_annotations
from ml.train_parser.layout import text_digest


def case(ranges, starts, lines=("private", "context", "never", "printed")):
    return {
        "line_count": len(lines),
        "digest": text_digest(list(lines)),
        "ranges": ranges,
        "starts": starts,
    }


def test_reports_scope_section_and_entry_agreement_without_text():
    result = compare_annotations(
        case([["experience", 0, 2]], [0]),
        case([["experience", 0, 1], ["education", 1, 3]], [0, 1]),
    )
    assert result["annotator_a_only_lines"] == 0
    assert result["annotator_b_only_lines"] == 1
    assert result["common_lines"] == 2
    assert result["section_agreement"] == {"matches": 1, "common_lines": 2, "rate": 0.5}
    assert result["entry_boundary_agreement"]["common_boundaries"] == 1
    assert "private" not in str(result)


def test_template_binds_trimmed_nonempty_lines_without_source_material():
    template = blank_case("  Private name\n\n  Private address \n")
    assert template == case([], [], ("Private name", "Private address"))
    assert "Private" not in str(template)


@pytest.mark.parametrize(
    "bad",
    [
        {"line_count": 3, "digest": "x" * 64, "ranges": [["experience", 0, 4]], "starts": []},
        {"line_count": 3, "digest": "x" * 64, "ranges": [["invalid", 0, 1]], "starts": []},
        {"line_count": 3, "digest": "x" * 64, "ranges": [["experience", 0, 2], ["education", 1, 3]], "starts": []},
        {"line_count": 3, "digest": "x" * 64, "ranges": [["experience", 0, 1]], "starts": [2]},
    ],
)
def test_rejects_malformed_ranges_and_starts(bad):
    bad["digest"] = "a" * 64
    with pytest.raises(ValueError):
        compare_annotations(bad, bad)


def test_disjoint_scopes_do_not_claim_perfect_agreement():
    result = compare_annotations(case([["skills", 0, 1]], []), case([["projects", 1, 4]], [1]))
    assert result["entry_boundary_agreement"]["rate"] is None
    assert result["section_agreement"]["rate"] is None


def test_rejects_annotations_for_different_documents():
    a = case([["experience", 0, 1]], [])
    b = case([["experience", 0, 1]], [], ("different", "context", "only"))
    with pytest.raises(ValueError, match="identical extracted lines"):
        compare_annotations(a, b)


def test_rejects_non_integer_range_boundaries():
    malformed = case([["experience", False, 1]], [])
    with pytest.raises(ValueError):
        compare_annotations(malformed, malformed)
