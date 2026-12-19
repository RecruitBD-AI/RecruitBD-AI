import gzip
import hashlib
import json
import pytest

from backend.schemas import CV
from ml.train_parser.context_pilot import labels, load_split
from ml.train_parser.documents import FAMILIES, documents, generate
from ml.train_parser.layout import features, synthetic_features, text_digest
from ml.train_parser.probe_context import score_ranges
from ml.train_parser.variation import training_view


def test_document_views_preserve_schema_ownership_and_exclusive_splits():
    identities = {}
    families = {}
    for d in documents(200, 42):
        cv = d["cv"]
        CV.model_validate(cv)
        assert identities.setdefault(d["identity"], (cv, d["split"])) == (cv, d["split"])
        assert families.setdefault(d["family"], d["split"]) == d["split"]
        assert len(labels(d)) == len(d["lines"])
        starts = []
        for line in d["lines"]:
            if line["role"] == "start":
                starts.append(line["owner"])
            prev = 0
            for span in line["entities"]:
                path = span["path"]
                assert prev <= span["start"] < span["end"] <= len(line["text"])
                prev = span["end"]
                node = cv
                for key in path.split("/"):
                    node = node[int(key)] if isinstance(node, list) else node[key]
                assert isinstance(node, str)
                if path.startswith(("education/", "experience/")):
                    assert path.startswith(line["owner"] + "/") and line["owner"] == starts[-1]
                if "@" in node:
                    assert node == line["text"][span["start"] : span["end"]]
                    assert (line["owner"] == "candidate") == (node == cv["email"])
        assert sorted(starts) == sorted(
            ["candidate"] + [f"{group}/{i}" for group in ("experience", "education") for i in range(len(cv[group]))]
        )
    assert len(identities) == 100
    assert set(families) == {family for values in FAMILIES.values() for family in values}


def test_reproducible_manifest_and_context_loader(tmp_path):
    manifest = generate(tmp_path, 100, 42)
    assert manifest == generate(tmp_path, 100, 42)
    assert manifest["counts"] == {"train": 80, "dev": 10, "test": 10}
    for split in FAMILIES:
        raw = gzip.decompress((tmp_path / f"{split}.jsonl.gz").read_bytes())
        assert hashlib.sha256(raw).hexdigest() == manifest["sha256_uncompressed"][split]
        assert load_split(tmp_path, split, 2) == [json.loads(row) for row in raw.splitlines()[:2]]


def test_variation_preserves_entry_counts_and_excludes_holdouts():
    for doc in documents(40, 42):
        if doc["split"] != "train":
            with pytest.raises(ValueError):
                training_view(doc, 42)
            continue
        view = training_view(doc, 42)
        assert view == training_view(doc, 42)
        for role in ("heading", "start"):
            assert [r["section"] for r in view["lines"] if r["role"] == role] == [
                r["section"] for r in doc["lines"] if r["role"] == role
            ]
        assert {r["section"] for r in view["lines"] if r["role"] == "body"} >= {
            r["section"] for r in doc["lines"] if r["section"] in {"awards", "publications"}
        }


def test_private_probe_ignores_unannotated_regions_and_rejects_shifted_text():
    case = {"line_count": 4, "ranges": [["projects", 1, 4]], "starts": [2]}
    result = score_ranges(case, ["contact", "projects", "projects", "skills"], ["start", "heading", "start", "start"])
    assert result["correct_sections"] == 2 and result["correct_starts"] == 1 and result["predicted_starts"] == 2
    with pytest.raises(ValueError):
        score_ranges(case, [], [])


def test_pdf_style_features_are_relative_and_do_not_require_fonts():
    rows = [
        {"column": "left", "font_size": 15, "bold": True},
        {"column": "left", "font_size": 10},
        {"column": "right", "font_size": 10},
        {"column": "right"},
    ]
    assert features(rows) == [[1, 1, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]]
    assert features([{}, {}]) == [[0, 0, 0], [0, 0, 0]]
    assert text_digest(["a", "bc"]) != text_digest(["ab", "c"])


def test_layout_views_keep_alignment_without_mutating_document():
    doc = next(d for d in documents(40, 42) if d["split"] == "train")
    for view in (doc, training_view(doc, 42)):
        before = json.dumps(view)
        styles = synthetic_features(view, 42)
        assert len(styles) == len(view["lines"])
        assert styles == synthetic_features(view, 42)
        assert all(len(row) == 3 and all(-1 <= v <= 1 for v in row) for row in styles)
        assert json.dumps(view) == before
