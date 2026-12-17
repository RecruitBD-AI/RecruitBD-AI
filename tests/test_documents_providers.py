import asyncio
from types import SimpleNamespace
import zipfile

import docx
import httpx
import pytest

from backend.app import extract_process
from backend.config import Settings
from backend.extraction import DocumentError, extract_text, inspect_document
from backend.providers import GeminiParser, OllamaParser, ProviderError, gemini_json_schema, validate_output
from backend.schemas import CV, MatchAdvice


def test_docx_tables_headers_and_process(tmp_path):
    document = docx.Document()
    document.add_paragraph("Developer")
    document.add_table(rows=1, cols=2).cell(0, 0).text = "Python"
    document.sections[0].header.paragraphs[0].text = "Dhaka"
    path = tmp_path / "cv.docx"
    document.save(str(path))
    text = extract_text(path, "docx", 20, 30000)
    assert all(word in text for word in ("Developer", "Python", "Dhaka"))
    assert "Python" in asyncio.run(extract_process(path, "docx", Settings()))


def test_docx_subprocess_preserves_bangla_and_non_ascii_text(tmp_path):
    document = docx.Document()
    text = "ঢাকা — সফটওয়্যার প্রকৌশলী — Python"
    document.add_paragraph(text)
    path = tmp_path / "bangla.docx"
    document.save(str(path))
    assert text in asyncio.run(extract_process(path, "docx", Settings(_env_file=None)))


def test_signature_empty_and_expanded_archive_limits(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"not a pdf")
    with pytest.raises(DocumentError):
        inspect_document(path, "pdf")
    path = tmp_path / "empty.docx"
    docx.Document().save(str(path))
    with pytest.raises(DocumentError, match="OCR"):
        extract_text(path, "docx", 20, 30000)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "x")
        archive.writestr("word/document.xml", b"x" * (8 * 1024 * 1024 + 1))
    with pytest.raises(DocumentError, match="oversized"):
        inspect_document(path, "docx")


def test_character_limit(tmp_path):
    document = docx.Document()
    document.add_paragraph("x" * 100)
    path = tmp_path / "long.docx"
    document.save(str(path))
    with pytest.raises(DocumentError, match="too much text"):
        extract_text(path, "docx", 20, 50)


def test_output_validation():
    assert validate_output('{"skills":["Python"]}').skills == ["Python"]
    for raw in (None, "not json", '{"skills":[42]}', '{"unknown":"value"}', "x" * 128001):
        with pytest.raises(ProviderError):
            validate_output(raw)


def test_gemini_sdk_schema_and_async_call_without_network():
    from google.genai import types

    parser = object.__new__(GeminiParser)
    parser.settings, parser.types = Settings(google_api_key="fixture"), types
    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text='{"skills":["Python"]}')

    parser.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    assert asyncio.run(parser.parse("CV text")).skills == ["Python"]
    assert calls[0]["contents"] == "CV text"
    assert calls[0]["config"].response_mime_type == "application/json"
    assert calls[0]["config"].response_json_schema is not None
    assert calls[0]["config"].automatic_function_calling.disable is True
    for model_cls in (CV, MatchAdvice):
        dumped = str(gemini_json_schema(model_cls))
        assert "additionalProperties" not in dumped
        assert "maxLength" not in dumped
        assert "maxItems" not in dumped


def test_ollama_is_optional_remote_json_service():
    parser = OllamaParser(Settings(parser_provider="ollama", ollama_url="https://remote.test"))

    async def run():
        await parser.client.aclose()
        parser.client = httpx.AsyncClient(
            base_url="https://remote.test",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"message": {"content": '{"skills":["SQL"]}'}})
            ),
        )
        try:
            assert (await parser.parse("CV text")).skills == ["SQL"]
        finally:
            await parser.close()

    asyncio.run(run())


def test_image_magic_bytes_and_multimodal_document_parsing(tmp_path):
    png = tmp_path / "cv.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    inspect_document(png, "png")
    bad_png = tmp_path / "bad.png"
    bad_png.write_bytes(b"not a png")
    with pytest.raises(DocumentError, match="PNG"):
        inspect_document(bad_png, "png")
    jpg = tmp_path / "cv.jpg"
    jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)
    inspect_document(jpg, "jpg")
    webp = tmp_path / "cv.webp"
    webp.write_bytes(b"RIFF\x10\x00\x00\x00WEBP" + b"\x00" * 8)
    inspect_document(webp, "webp")

    from google.genai import types

    parser = object.__new__(GeminiParser)
    parser.settings, parser.types = Settings(google_api_key="fixture"), types
    calls = []

    async def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text='{"skills":["AutoCAD"]}')

    parser.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    cv = asyncio.run(parser.parse_document(b"%PDF-1.4 scanned", "application/pdf"))
    assert cv.skills == ["AutoCAD"]
    assert isinstance(calls[0]["contents"], list)

    ollama = OllamaParser(Settings(parser_provider="ollama", ollama_url="https://remote.test"))
    with pytest.raises(ProviderError) as exc:
        asyncio.run(ollama.parse_document(b"%PDF-1.4", "application/pdf"))
    assert exc.value.status == 422
    asyncio.run(ollama.close())
