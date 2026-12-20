"""Deterministic, text-only PDF rendering for synthetic parser examples."""

from pathlib import Path


PAGE_W, PAGE_H = 612.0, 792.0
MARGIN = 48.0


def _validate_text(text):
    text = str(text)
    # Helvetica's WinAnsi encoding covers Latin-1 plus the requested typographic dashes.
    for char in text:
        code = ord(char)
        if code > 255 and char not in "\u2013\u2014":
            raise ValueError(f"Unsupported character U+{code:04X} in PDF text")
        if code < 32 or 127 <= code <= 159:
            raise ValueError(f"Unsupported control character U+{code:04X} in PDF text")
    return text


def _wrap(text, canvas, font, size, width):
    """Word-wrap without changing source words; split exceptionally long tokens."""
    result = []
    for source_line in text.splitlines() or [""]:
        words = source_line.split()
        if not words:
            result.append("")
            continue
        current = ""
        for word in words:
            if canvas.stringWidth(word, font, size) > width:
                if current:
                    result.append(current)
                    current = ""
                part = ""
                for char in word:
                    if part and canvas.stringWidth(part + char, font, size) > width:
                        result.append(part)
                        part = ""
                    part += char
                current = part
            elif not current or canvas.stringWidth(current + " " + word, font, size) <= width:
                current = f"{current} {word}".strip()
            else:
                result.append(current)
                current = word
        if current:
            result.append(current)
    return result or [""]


def render_pdf(doc, path):
    """Write one synthetic CV PDF and return its physically rendered text lines."""
    from reportlab.pdfgen import canvas as pdf_canvas

    family = doc.get("family")
    if family not in {"single", "sidebar", "print"}:
        raise ValueError(f"Unsupported PDF family: {family!r}")
    rows = list(doc.get("lines", []))
    for row in rows:
        _validate_text(row.get("text", ""))

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pdf = pdf_canvas.Canvas(str(target), pagesize=(PAGE_W, PAGE_H), pageCompression=0, invariant=1)
    pdf.setTitle(str(doc.get("id", "synthetic-cv")))
    emitted = []
    y = PAGE_H - MARGIN

    def ensure_room(height):
        nonlocal y
        if y - height < MARGIN:
            pdf.showPage()
            y = PAGE_H - MARGIN

    def draw_row(row, x, width, *, top=False):
        nonlocal y
        role = row.get("role", "body")
        size = (17 if role == "start" else 11) if top else (13 if role == "heading" else 10)
        font = "Times-Roman" if family == "print" else "Helvetica"
        if family == "print" and not top:
            size += 1
        if role in {"start", "heading"}:
            font = "Times-Bold" if family == "print" else "Helvetica-Bold"
        lines = _wrap(str(row.get("text", "")), pdf, font, size, width)
        if y < PAGE_H - MARGIN:
            y -= 5 if role == "heading" else 2
        for index, text in enumerate(lines):
            ensure_room(size + 5)
            pdf.setFont(font, size)
            pdf.drawString(x, y - size, text)
            emitted.append(
                {
                    "text": text,
                    "section": row.get("section"),
                    "role": role if index == 0 or role == "heading" else "body",
                    "owner": row.get("owner"),
                }
            )
            y -= size + 4

    if family != "sidebar":
        inset = MARGIN + 36 if family == "print" else MARGIN
        for row in rows:
            draw_row(row, inset, PAGE_W - 2 * inset, top=row["section"] == "contact")
    else:
        # Extraction reconstructs a banner first, then the complete left and right columns.
        banner = [r for r in rows if r.get("section") == "contact"]
        remaining = [r for r in rows if r.get("section") != "contact"]
        left = [
            r for r in remaining if r.get("column", int(r.get("section") in {"skills", "references", "education"})) == 1
        ]
        right = [r for r in remaining if r not in left]
        for row in banner:
            draw_row(row, MARGIN, PAGE_W - 2 * MARGIN, top=True)
        start_y = min(y - 7, PAGE_H - 150)
        column_gap = 24
        col_width = (PAGE_W - 2 * MARGIN - column_gap) / 2
        for x, column_rows in ((MARGIN, left), (MARGIN + col_width + column_gap, right)):
            y = start_y
            for row in column_rows:
                draw_row(row, x, col_width)
            # Columns are independently flowed; extraction reads left before right.

    pdf.save()
    return emitted
