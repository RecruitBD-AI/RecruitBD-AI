import json

import numpy as np
import pytest

from ml.train_parser.calibration import (
    binary_start,
    fit_temperature,
    log_probs,
    private_document,
    review_comparison,
    summary,
)
from ml.train_parser.context_pilot import SECTIONS
from ml.train_parser.layout import text_digest


def test_temperature_softens_overconfident_scores_without_changing_class():
    x = np.array([[20.0, 0.0], [20.0, 0.0], [0.0, 20.0]])
    y = np.array([0, 1, 1])
    t = fit_temperature(x, y)
    raw, scaled = summary(x, y, 1), summary(x, y, t)
    assert t > 1 and scaled["nll"] < raw["nll"]
    assert raw["correct"] == scaled["correct"] == 2
    assert raw["accepted_errors"] == scaled["errors_sent_to_review"] == 1
    assert scaled["accepted"] == 0


def test_probability_metrics_and_start_collapsing():
    x = np.array([[1000.0, 1000.0], [0, 0]])
    stats = summary(x, np.array([0, 1]), 1)
    assert stats["brier"] == 0.5 and stats["ece"] == 0
    roles = np.array([[1001.0, 1001.5, 1001.0], [-1000.0, -998.0, -1002.0]])
    binary = binary_start(roles)
    np.testing.assert_allclose(np.exp(log_probs(binary, 1))[:, 1], np.exp(log_probs(roles, 1))[:, 1])
    assert binary.argmax(1).tolist() == [0, 1]
    with pytest.raises(ValueError):
        fit_temperature(np.array([[np.nan, 0]]), np.array([0]))


def test_peer_ranking_preserves_review_budget_and_primary_labels():
    primary = np.array([[8.0, 0.0], [1.0, 0.0]])
    peer = np.array([[0.0, 8.0], [8.0, 0.0]])
    target = np.array([1, 0])
    assert summary(primary, target, 1)["accepted_errors"] == 1
    assert review_comparison(primary, target, [peer]) == {"accepted": 1, "accepted_errors": 0}
    assert review_comparison(primary, target, [primary]) == {"accepted": 1, "accepted_errors": 1}


def test_private_case_binds_exact_lines_and_skips_unscored_material(tmp_path, monkeypatch):
    source = ["Candidate", "Portfolio", "Research tool"]
    case = {"digest": text_digest(source), "line_count": 3, "ranges": [["projects", 1, 3]], "starts": [2]}
    annotations = tmp_path / "annotations.json"
    annotations.write_text(json.dumps(case))
    monkeypatch.setattr(
        "ml.train_parser.calibration.subprocess.check_output", lambda *a, **kw: json.dumps({"text": "\n".join(source)})
    )
    _, targets = private_document("python", "case.pdf", annotations)
    assert targets.tolist() == [[-1, -1], [SECTIONS.index("projects"), 0], [SECTIONS.index("projects"), 1]]
    source[2] = "Different content"
    with pytest.raises(ValueError, match="digest"):
        private_document("python", "case.pdf", annotations)
