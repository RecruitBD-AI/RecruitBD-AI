import pytest

from backend.extraction import extract_text
from ml.train_parser.pdf_render import render_pdf

pytest.importorskip("reportlab")


def _doc(family="single"):
    lines = [
        {"text": "Ada Lovelace", "section": "contact", "role": "start", "owner": "candidate"},
        {"text": "ada@example.test — +1 555 0100", "section": "contact", "role": "body", "owner": "candidate"},
        {"text": "Experience", "section": "experience", "role": "heading", "owner": None},
        {
            "text": "Analytical Engine — designed and documented a computing machine.",
            "section": "experience",
            "role": "body",
            "owner": "experience/0",
        },
    ]
    return {"id": "fixture", "family": family, "lines": lines}


@pytest.mark.parametrize("family", ["single", "print"])
def test_render_pdf_extracts_source_text(tmp_path, family):
    doc = _doc(family)
    path = tmp_path / "sample.pdf"
    result = render_pdf(doc, path)
    extracted = extract_text(path, "pdf", 20, 30000)
    assert path.read_bytes().startswith(b"%PDF-")
    for line in doc["lines"]:
        assert line["text"] in extracted
    assert result[0] == {"text": "Ada Lovelace", "section": "contact", "role": "start", "owner": "candidate"}


def test_wrap_continuation_is_body_and_heading_retains_role(tmp_path):
    doc = _doc()
    doc["lines"] = [
        {
            "text": "A deliberately very long heading that should wrap across lines " * 12,
            "section": "experience",
            "role": "heading",
            "owner": None,
        },
        {"text": "A long body line " * 30, "section": "experience", "role": "body", "owner": "experience/0"},
    ]
    rendered = render_pdf(doc, tmp_path / "wrapped.pdf")
    heading = [r for r in rendered if r["role"] == "heading"]
    assert len(heading) > 1
    assert all(r["role"] == "heading" for r in heading)
    assert any(r["role"] == "body" for r in rendered)


def test_rejects_unsupported_unicode(tmp_path):
    doc = _doc()
    doc["lines"][0]["text"] = "Ada 李"
    with pytest.raises(ValueError, match="Unsupported character"):
        render_pdf(doc, tmp_path / "bad.pdf")
