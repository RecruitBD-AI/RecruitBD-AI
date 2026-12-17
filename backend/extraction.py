"""Bounded text extraction. The API runs this module in a disposable process."""

import argparse
import json
import zipfile
from pathlib import Path

IMAGE_MIMES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}
SUPPORTED_EXTENSIONS = ("pdf", "docx", "png", "jpg", "jpeg", "webp")


class DocumentError(ValueError):
    pass


class ScannedDocumentError(DocumentError):
    """Raised when a valid PDF/image has no or sparse extractable text and needs vision/OCR."""


def inspect_document(path: Path, extension: str) -> None:
    with path.open("rb") as f:
        signature = f.read(12)
    if extension == "pdf":
        if not signature.startswith(b"%PDF-"):
            raise DocumentError("The file is not a valid PDF.")
    elif extension == "docx":
        try:
            with zipfile.ZipFile(path) as archive:
                members = archive.infolist()
                names = {m.filename for m in members}
                if not {"word/document.xml", "[Content_Types].xml"} <= names:
                    raise DocumentError("The file is not a DOCX document.")
                if len(members) > 2000 or sum(m.file_size for m in members) > 20 * 1024 * 1024:
                    raise DocumentError("The expanded document is too large.")
                if any(m.file_size > 8 * 1024 * 1024 or m.flag_bits & 1 for m in members):
                    raise DocumentError("The document contains an oversized or encrypted part.")
        except zipfile.BadZipFile as exc:
            raise DocumentError("The file is not a valid DOCX archive.") from exc
    elif extension == "png":
        if not signature.startswith(b"\x89PNG\r\n\x1a\n"):
            raise DocumentError("The file is not a valid PNG image.")
    elif extension in {"jpg", "jpeg"}:
        if not signature.startswith(b"\xff\xd8\xff"):
            raise DocumentError("The file is not a valid JPEG image.")
    elif extension == "webp":
        if not (signature.startswith(b"RIFF") and signature[8:12] == b"WEBP"):
            raise DocumentError("The file is not a valid WebP image.")
    else:
        raise DocumentError("Only PDF, DOCX, PNG, JPG, and WebP files are supported.")


def extract_text(path: Path, extension: str, max_pages: int, max_chars: int) -> str:
    inspect_document(path, extension)
    if extension in IMAGE_MIMES:
        raise ScannedDocumentError("Image CVs require vision parsing or OCR.")
    parts = []
    total = 0

    def add(text: str) -> None:
        nonlocal total
        text = text.strip()
        total += len(text) + 1
        if total > max_chars:
            raise DocumentError("The document contains too much text; upload a shorter CV.")
        if text:
            parts.append(text)

    if extension == "pdf":
        import pdfplumber

        has_images = False
        page_count = 0
        with pdfplumber.open(path) as document:
            page_count = len(document.pages)
            if page_count > max_pages:
                raise DocumentError("The document has too many pages.")
            for page in document.pages:
                if page.images:
                    has_images = True
                add(page.extract_text() or "")
        text = "\n".join(dict.fromkeys(parts))
        if not text:
            raise ScannedDocumentError("No text was found. A scanned CV needs OCR before uploading.")
        if has_images and len(text) / max(page_count, 1) < 80:
            raise ScannedDocumentError("Scanned or image-based PDF detected; vision parsing or OCR is required.")
        return text
    else:
        import docx

        document = docx.Document(str(path))

        def container_text(container) -> None:
            for paragraph in container.paragraphs:
                add(paragraph.text)
            for table in container.tables:
                for row in table.rows:
                    add(" | ".join(cell.text for cell in row.cells))

        container_text(document)
        for section in document.sections:
            for container in (
                section.header,
                section.first_page_header,
                section.even_page_header,
                section.footer,
                section.first_page_footer,
                section.even_page_footer,
            ):
                container_text(container)
    text = "\n".join(dict.fromkeys(parts))
    if not text:
        raise DocumentError("No text was found. A scanned CV needs OCR before uploading.")
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("extension", choices=list(SUPPORTED_EXTENSIONS))
    parser.add_argument("--max-pages", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=30_000)
    args = parser.parse_args()
    try:
        text = extract_text(args.path, args.extension, args.max_pages, args.max_chars)
        # ASCII JSON framing is portable across Windows pipe encodings. json.loads
        # restores the original Bangla/Unicode text in the parent process.
        print(json.dumps({"text": text}))
        return 0
    except ScannedDocumentError as exc:
        print(json.dumps({"error": str(exc), "needs_vision": True}))
        return 3
    except DocumentError as exc:
        print(json.dumps({"error": str(exc)}))
    except Exception:
        print(json.dumps({"error": "The document could not be read. Upload a valid PDF, DOCX, or image CV."}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
