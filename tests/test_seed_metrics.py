import pytest

from ml.train_parser.seed_metrics import summarize


def _groups(scale=1):
    return {
        "original": {
            "start": {
                "lines": 10,
                "true_starts": 2 * scale,
                "false_starts": scale,
                "expected_starts": 4,
            },
            "section": {"lines": 10, "correct": 8},
        },
        "private_1": {
            "start": {
                "lines": 2,
                "true_starts": 1,
                "false_starts": 1,
                "expected_starts": 1,
            },
            "section": {"lines": 2, "correct": 1},
        },
        "private_2": {
            "start": {
                "lines": 3,
                "true_starts": 1,
                "false_starts": 0,
                "expected_starts": 2,
            },
            "section": {"lines": 3, "correct": 2},
        },
    }


def _report():
    return {
        "extracted_42": _groups(),
        "negatives_42": _groups(2),
        "extracted_73": _groups(2),
        "negatives_73": _groups(),
    }


def test_summary_has_paired_seed_metrics_and_ranges():
    result = summarize(_report())

    assert result["seeds"] == [42, 73]
    assert result["per_seed"]["42"]["original"]["extracted"]["start_f1"] == pytest.approx(4 / 7)
    assert result["per_seed"]["42"]["original"]["paired_difference"]["false_starts"] == 1
    assert result["summary"]["original"]["paired_difference"]["false_starts"]["mean"] == 0
    assert result["summary"]["original"]["paired_difference"]["start_f1"]["min"] < 0
    assert result["per_seed"]["42"]["private"]["extracted"]["section_accuracy"] == pytest.approx(3 / 5)
    assert result["summary"]["private"]["extracted"]["section_accuracy"]["min"] == pytest.approx(3 / 5)


def test_requires_matched_seeds_groups_and_denominators():
    report = _report()
    del report["negatives_73"]
    with pytest.raises(ValueError, match="matched seeds"):
        summarize(report)

    report = _report()
    report["negatives_42"]["other"] = report["negatives_42"].pop("original")
    with pytest.raises(ValueError, match="group mismatch"):
        summarize(report)

    report = _report()
    report["negatives_42"]["original"]["section"]["lines"] = 9
    with pytest.raises(ValueError, match="denominator mismatch"):
        summarize(report)


def test_groups_must_match_across_seeds():
    report = _report()
    del report["extracted_73"]["private_2"]
    del report["negatives_73"]["private_2"]
    with pytest.raises(ValueError, match="groups must match across seeds"):
        summarize(report)


def test_denominators_must_match_across_seeds():
    report = _report()
    for key in ("extracted_73", "negatives_73"):
        report[key]["original"]["start"]["expected_starts"] = 5
    with pytest.raises(ValueError, match="denominator mismatch"):
        summarize(report)
