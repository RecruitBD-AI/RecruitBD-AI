import pytest

from ml.train_parser.pdf_dataset import align, roundtrip
from ml.train_parser.pdf_profiles import profiles
from ml.train_parser.pdf_pilot import training_mix
from ml.train_parser.negative_views import add_negatives
from ml.train_parser.context_pilot import owner_targets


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
