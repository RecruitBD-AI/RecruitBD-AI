"""Bounded text extraction with 2-column PDF recovery and optional local ONNX OCR.

The API runs this module in a disposable subprocess so document parsers and OCR
buffers are reclaimed immediately after each upload.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import zipfile
from statistics import median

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


def _group_words_with_layout(words: list[dict], y_tolerance: float = 3.0) -> list[dict]:
    """Group words while retaining coordinates for adaptive candidate scoring."""
    if not words:
        return []
    ordered = sorted(words, key=lambda w: (float(w["top"]), float(w["x0"])))
    groups: list[list[dict]] = []
    for word in ordered:
        if not groups or abs(float(word["top"]) - float(groups[-1][0]["top"])) > y_tolerance:
            groups.append([word])
        else:
            groups[-1].append(word)
    result = []
    for group in groups:
        group.sort(key=lambda w: float(w["x0"]))
        text = " ".join(str(w.get("text", "")).strip() for w in group if str(w.get("text", "")).strip())
        if text:
            line = {
                "text": text,
                "top": min(float(w["top"]) for w in group),
                "bottom": max(float(w.get("bottom", w["top"])) for w in group),
                "words": len(group),
                "x0": min(float(w["x0"]) for w in group),
                "x1": max(float(w.get("x1", w["x0"])) for w in group),
            }
            chars = [c for w in group for c in w.get("chars", []) if c.get("size")]
            if chars:
                line["font_size"] = median(float(c["size"]) for c in chars)
                line["bold"] = sum("bold" in c.get("fontname", "").lower() for c in chars) > len(chars) / 2
            result.append(line)
    return result


def _score_layout_candidate(lines: list[dict]) -> float:
    """Prefer natural word segmentation over both fragments and joined words."""
    if not lines:
        return float("-inf")
    words = [word for line in lines for word in line["text"].split()]
    if not words:
        return float("-inf")
    fragments = sum(len(word) == 1 and word.isalpha() for word in words)
    prose = [word for word in words if "@" not in word and "/" not in word]
    joined = sum(max(0, len(word) - 18) for word in prose)
    camel_joined = sum(len(re.findall(r"[a-z][A-Z]", word)) for word in prose)
    # Reward recovery of spaced headings even for uppercase text without camel-case transitions.
    headings = sum(line["text"].isupper() and 2 <= line["words"] <= 6 and len(line["text"]) <= 55 for line in lines)
    coverage = sum(len(word) for word in words)
    # A typical between-line gap is relative to the extracted glyph height, so
    # documents rendered at different scales receive comparable scores.
    gaps = [max(0.0, current["top"] - previous["bottom"]) for previous, current in zip(lines, lines[1:])]
    heights = [max(1.0, line["bottom"] - line["top"]) for line in lines]
    scale = sorted(heights)[len(heights) // 2]
    normalized = [gap / scale for gap in gaps]
    if normalized:
        # Penalize irregular spacing without punishing intentional paragraph gaps.
        ordered = sorted(normalized)
        median = ordered[len(ordered) // 2]
        dispersion = sum(min(abs(gap - median), 3.0) for gap in normalized) / len(normalized)
    else:
        dispersion = 0.0
    return coverage + 2.0 * headings - 7.0 * fragments - 0.7 * joined - 4.0 * camel_joined - 0.35 * dispersion


def _best_word_candidate(page) -> list[dict]:
    """Choose one word segmentation before gutter detection."""
    best_words: list[dict] = []
    best_score = float("-inf")
    for params in (
        {"x_tolerance": 3.0},
        {"x_tolerance": 2.0},
        {"x_tolerance": 1.5},
        {"x_tolerance": 1.0},
        {"x_tolerance_ratio": 0.18},
    ):
        try:
            extracted = page.extract_words(
                keep_blank_chars=False,
                use_text_flow=False,
                return_chars=True,
                **params,
            )
        except (TypeError, ValueError):
            if best_words:
                continue
            return page.extract_words(keep_blank_chars=False, use_text_flow=False)
        if extracted:
            # Horizontal word tolerance never changes vertical line tolerance.
            score = _score_layout_candidate(_group_words_with_layout(extracted, 3.0))
            if score > best_score:
                best_words, best_score = extracted, score
    return best_words


def extract_pdf_page_layout(page) -> list[dict]:
    """Retain line coordinates and typography within the isolated extraction process."""
    words = _best_word_candidate(page)
    if not words:
        return []

    adaptive_lines = _group_words_with_layout(words, y_tolerance=3.0)
    page_width = float(getattr(page, "width", 0.0) or 0.0)
    if page_width <= 0 or len(words) < 12:
        return adaptive_lines

    # Detect a clean two-column gutter near the center of the page (30%..65% width).
    gutter_candidates = [page_width * ratio for ratio in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)]
    best_gutter = None
    best_score = 0
    page_height = float(getattr(page, "height", 800.0) or 800.0)
    banner_cutoff = page_height * 0.18
    body = [w for w in words if float(w["top"]) > banner_cutoff]
    for gx in gutter_candidates:
        # A gutter needs whitespace on both sides, even between short words.
        left = sum(float(w["x1"]) <= gx - 4 for w in body)
        right = sum(float(w["x0"]) >= gx + 4 for w in body)
        overlap = len(body) - left - right
        if overlap <= int(len(body) * 0.01) and left >= 6 and right >= 6:
            score = min(left, right)
            if score > best_score:
                best_score = score
                best_gutter = gx

    if best_gutter is None:
        return adaptive_lines

    banner = [w for w in words if float(w["top"]) <= banner_cutoff]
    left_col = [w for w in body if (float(w["x0"]) + float(w["x1"])) / 2 < best_gutter]
    right_col = [w for w in body if (float(w["x0"]) + float(w["x1"])) / 2 >= best_gutter]
    return [
        {**line, "column": column}
        for column, region in (("banner", banner), ("left", left_col), ("right", right_col))
        for line in _group_words_with_layout(region)
    ]


def extract_pdf_page_layout_text(page) -> str:
    """Reconstruct reading order, joining a split heading only when typography supports it."""
    try:
        lines = extract_pdf_page_layout(page)
    except Exception:
        return page.extract_text() or ""
    if not lines:
        return page.extract_text() or ""
    output = []
    for i, line in enumerate(lines):
        text = line["text"]
        if i and line.get("bold") and text.isupper():
            previous = lines[i - 1]
            if (
                previous.get("bold")
                and previous.get("column") == line.get("column")
                and previous["text"].isupper()
                and previous["text"].endswith((" AND", " &"))
                and abs(line["x0"] - previous["x0"]) < 5
                and line["top"] - previous["bottom"] < line["font_size"]
            ):
                output[-1] += " " + text
                continue
        output.append(text)
    return "\n".join(output)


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
