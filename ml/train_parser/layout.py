"""Observable line features shared by the synthetic pilot and local PDF diagnostics."""

import json
import hashlib
import random
import sys
from statistics import median

WIDTH = 3


def text_digest(lines):
    return hashlib.sha256("\n".join(lines).encode("utf8")).hexdigest()


def features(rows):
    typical = median([r["font_size"] for r in rows if r.get("font_size")] or [1])
    result = []
    for i, row in enumerate(rows):
        size = row.get("font_size") or typical
        change = i > 0 and row.get("column") != rows[i - 1].get("column")
        result.append([float(bool(row.get("bold"))), max(-1.0, min(1.0, 4 * (size / typical - 1))), float(change)])
    return result


def synthetic_features(doc, seed):
    """Simulate noisy styles for augmented text without changing its wording or label sequence."""
    rng = random.Random(f"layout:{seed}:{doc['id']}")
    heading_size = rng.choice([10, 11, 12, 14])
    start_size = rng.choice([10, 10, 10, 11])
    plain = rng.random() < 0.15
    rows = []
    for row in doc["lines"]:
        role = row["role"]
        size = {"heading": heading_size, "start": start_size, "body": 10}[role]
        if rng.random() < 0.1:
            size = rng.choice([9, 10, 11])
        bold = row.get("bold", rng.random() < (0.8 if role != "body" else 0.08))
        rows.append({"bold": bold and not plain, "font_size": 10 if plain else size, "column": row.get("column")})
    return features(rows)


def read_pdf(path):
    import pdfplumber
    from backend.extraction import extract_pdf_page_layout

    rows = []
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) > 20:
            raise ValueError("PDF exceeds probe page limit")
        for page in pdf.pages:
            rows.extend(extract_pdf_page_layout(page))
            if sum(len(row["text"]) + 1 for row in rows) > 30000:
                raise ValueError("PDF exceeds probe text limit")
    return {"digest": text_digest([row["text"].strip() for row in rows]), "features": features(rows)}


if __name__ == "__main__":
    print(json.dumps(read_pdf(sys.argv[1])))
