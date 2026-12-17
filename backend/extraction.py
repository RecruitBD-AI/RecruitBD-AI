"""Bounded text extraction with 2-column PDF recovery and optional local ONNX OCR.

The API runs this module in a disposable subprocess so document parsers and OCR
buffers are reclaimed immediately after each upload.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import zipfile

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


def local_ocr_available() -> bool:
    return importlib.util.find_spec("rapidocr_onnxruntime") is not None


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


def _group_words_into_lines(words: list[dict], y_tolerance: float = 3.0) -> list[str]:
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (round(float(w["top"]) / y_tolerance), float(w["x0"])))
    lines: list[list[dict]] = []
    for word in ordered:
        top = float(word["top"])
        if not lines or abs(top - float(lines[-1][0]["top"])) > y_tolerance:
            lines.append([word])
        else:
            lines[-1].append(word)
    result = []
    for group in lines:
        group.sort(key=lambda w: float(w["x0"]))
        line_text = " ".join(str(w.get("text", "")).strip() for w in group if str(w.get("text", "")).strip())
        if line_text:
            result.append(line_text)
    return result


def extract_pdf_page_layout_text(page) -> str:
    """Reconstruct natural reading order for 1-column and 2-column resume PDFs."""
    try:
        words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    except Exception:
        return page.extract_text() or ""
    if not words:
        return page.extract_text() or ""

    page_width = float(getattr(page, "width", 0.0) or 0.0)
    if page_width <= 0 or len(words) < 12:
        return "\n".join(_group_words_into_lines(words))

    # Detect a clean two-column gutter near the center of the page (30%..65% width).
    gutter_candidates = [page_width * ratio for ratio in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)]
    best_gutter = None
    best_score = 0
    for gx in gutter_candidates:
        crossing = [w for w in words if float(w["x0"]) < gx - 4 and float(w["x1"]) > gx + 4]
        left = [w for w in words if float(w["x1"]) <= gx + 4]
        right = [w for w in words if float(w["x0"]) >= gx - 4]
        # Allow a full-width name/header banner at the very top (top < 18% of page height).
        page_height = float(getattr(page, "height", 800.0) or 800.0)
        body_crossing = [w for w in crossing if float(w["top"]) > page_height * 0.18]
        if len(body_crossing) <= max(2, int(len(words) * 0.04)) and len(left) >= 6 and len(right) >= 6:
            score = min(len(left), len(right))
            if score > best_score:
                best_score = score
                best_gutter = gx

    if best_gutter is None:
        return "\n".join(_group_words_into_lines(words))

    page_height = float(getattr(page, "height", 800.0) or 800.0)
    banner_cutoff = page_height * 0.18
    banner = [w for w in words if float(w["top"]) <= banner_cutoff]
    body = [w for w in words if float(w["top"]) > banner_cutoff]
    left_col = [w for w in body if (float(w["x0"]) + float(w["x1"])) / 2 < best_gutter]
    right_col = [w for w in body if (float(w["x0"]) + float(w["x1"])) / 2 >= best_gutter]
    lines = _group_words_into_lines(banner) + _group_words_into_lines(left_col) + _group_words_into_lines(right_col)
    return "\n".join(lines)


def _run_local_ocr(path: Path, extension: str, max_pages: int, max_chars: int) -> str | None:
    """Run optional CPU ONNX RapidOCR on scanned PDFs or image CVs."""
    if not local_ocr_available():
        return None
    from rapidocr_onnxruntime import RapidOCR

    engine = RapidOCR()
    parts: list[str] = []
    total = 0

    def add_line(text: str) -> None:
        nonlocal total
        text = text.strip()
        if not text:
            return
        total += len(text) + 1
        if total > max_chars:
            raise DocumentError("The document contains too much text; upload a shorter CV.")
        parts.append(text)

    if extension in IMAGE_MIMES:
        result, _ = engine(str(path))
        for item in result or []:
            if len(item) >= 2 and isinstance(item[1], str):
                add_line(item[1])
    elif extension == "pdf":
        import numpy as np
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            if len(pdf) > max_pages:
                raise DocumentError("The document has too many pages.")
            for page_idx in range(len(pdf)):
                page = pdf[page_idx]
                bitmap = page.render(scale=150 / 72)
                pil_img = bitmap.to_pil()
                result, _ = engine(np.asarray(pil_img))
                for item in result or []:
                    if len(item) >= 2 and isinstance(item[1], str):
                        add_line(item[1])
        finally:
            pdf.close()

    text = "\n".join(dict.fromkeys(parts))
    return text if len(text) >= 40 else None


def extract_text(
    path: Path,
    extension: str,
    max_pages: int,
    max_chars: int,
    *,
    enable_local_ocr: bool = False,
) -> str:
    inspect_document(path, extension)
    if extension in IMAGE_MIMES:
        if enable_local_ocr:
            ocr_text = _run_local_ocr(path, extension, max_pages, max_chars)
            if ocr_text:
                return ocr_text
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
                add(extract_pdf_page_layout_text(page))
        text = "\n".join(dict.fromkeys(parts))
        needs_ocr = (not text) or (has_images and len(text) / max(page_count, 1) < 80)
        if needs_ocr:
            if enable_local_ocr:
                ocr_text = _run_local_ocr(path, extension, max_pages, max_chars)
                if ocr_text:
                    return ocr_text
            if not text:
                raise ScannedDocumentError("No text was found. A scanned CV needs OCR before uploading.")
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
    parser.add_argument("--enable-local-ocr", action="store_true")
    args = parser.parse_args()
    try:
        text = extract_text(
            args.path,
            args.extension,
            args.max_pages,
            args.max_chars,
            enable_local_ocr=args.enable_local_ocr,
        )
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
