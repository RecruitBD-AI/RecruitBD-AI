from types import SimpleNamespace

import numpy as np
import pytest

from ml.train_parser.pdf_dataset import align, roundtrip
from ml.train_parser.pdf_profiles import profiles
from ml.train_parser.pdf_pilot import training_mix, private_groups, start_breakdown
from ml.train_parser.negative_views import add_negatives
from ml.train_parser.context_pilot import SECTIONS, owner_targets


def test_private_repeats_reject_duplicate_extractions(monkeypatch):
    monkeypatch.setattr("ml.train_parser.pdf_pilot.private_document", lambda *_: (["same", "lines"], None))
    args = SimpleNamespace(python=None, private=[("first", "a"), ("second", "b")])
    with pytest.raises(ValueError, match="Duplicate extracted"):
        private_groups(args)


def test_start_errors_are_attributed_to_the_gold_section():
    ids = np.array([SECTIONS.index(s) for s in ["skills", "projects", "projects", "projects"]])
    counts = start_breakdown(ids, np.array([0, 1, 0, 1]), np.array([True, True, True, False]))
    assert counts["skills"] == {"lines": 1, "expected": 0, "missed": 0, "extra": 1}
    assert counts["projects"] == {"lines": 3, "expected": 2, "missed": 1, "extra": 1}


def test_matched_seeds_share_frozen_vectors_and_separate_outputs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from ml.train_parser import context_pilot

    docs = {d["split"]: [d] for d in profiles(10, 81)}
    args = SimpleNamespace(seed=42, output=tmp_path, checkpoint=None)
    encodes = []

    def encode(checkpoint, texts, device):
        encodes.append(len(texts))
        return torch.zeros(len(texts), 8)

    runs = []

    def fit(run_args, docs, data, vectors, device, report, start, context_only):
        assert context_only and report["settings"]["seed"] == str(run_args.seed)
        runs.append((run_args.seed, run_args.output, id(vectors), id(data)))

    monkeypatch.setattr(context_pilot, "encode", encode)
    monkeypatch.setattr(context_pilot, "fit_heads", fit)
    context_pilot.train(args, documents=docs, context_only=True, seeds=[42, 73])
    assert len(encodes) == 1
    assert [r[:2] for r in runs] == [(42, tmp_path / "42"), (73, tmp_path / "73")]
    assert runs[0][2:] == runs[1][2:]
    assert args.output == tmp_path


def test_negative_views_preserve_anchors_and_do_not_modify_holdouts():
    for doc in profiles(30, 81):
        if doc["split"] != "train":
            with pytest.raises(ValueError):
                add_negatives(doc, 42)
            continue
        original = list(doc["lines"])
        view = add_negatives(doc, 42)
        assert view == add_negatives(doc, 42)
        assert doc["lines"] == original and len(view["lines"]) > len(original)
        assert [row for row in view["lines"] if row["role"] == "start"] == [
            row for row in original if row["role"] == "start"
        ]
        for i, anchor in enumerate(owner_targets(view)):
            if anchor:
                assert view["lines"][anchor - 1]["owner"] == view["lines"][i]["owner"]


def test_alignment_keeps_extracted_spacing_but_rejects_ambiguous_boundaries():
    rows = [{"text": "Work history", "role": "heading"}, {"text": "Example Ltd", "role": "start"}]
    result, status = align(rows, "Workhistory\nExample Ltd")
    assert status == "spacing" and result[0] == {"text": "Workhistory", "role": "heading"}
    assert rows[0]["text"] == "Work history"
    for value in ("Work history Example Ltd", "Example Ltd\nWork history", "Work history\nDifferent Ltd"):
        assert align(rows, value)[0] is None


def test_fixed_budget_replacement_excludes_holdouts_and_preserves_other_languages():
    base = [{"language": lang, "split": "train"} for lang in ("mixed", "en", "bn")]
    profile = {"split": "train", "language": "en", "id": "other"}
    mixed = training_mix(base, [{"source": profile}], "source")
    assert mixed == [base[0], profile, base[2]] and "id" not in base[1]
    with pytest.raises(ValueError):
        training_mix(base, [{"source": {"split": "test"}}], "source")
    with pytest.raises(ValueError):
        training_mix(base, [{"source": profile}] * 2, "source")


def test_profile_pdf_roundtrip_covers_three_families():
    pytest.importorskip("reportlab")
    docs = list(profiles(10, 81))
    for doc in (docs[0], docs[1], docs[9]):
        extracted, status = roundtrip(doc)
        assert status == "exact"
        assert extracted["identity"] == doc["identity"]
        assert len(extracted["lines"]) >= len(doc["lines"])
        if doc["family"] == "sidebar":
            assert len(extracted["lines"]) > len(doc["lines"])


def test_swapping_owners_cannot_pass_alignment(monkeypatch):
    doc = next(profiles(1, 81))
    rows = [dict(r) for r in doc["lines"]]
    rows[0]["owner"], rows[-1]["owner"] = rows[-1]["owner"], rows[0]["owner"]
    monkeypatch.setattr("ml.train_parser.pdf_render.render_pdf", lambda doc, path: rows)
    monkeypatch.setattr("backend.extraction.extract_text", lambda *args: "\n".join(r["text"] for r in rows))
    assert roundtrip(doc) == (None, "render_content")
