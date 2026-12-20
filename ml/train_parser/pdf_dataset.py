"""Round-trip invented profiles through PDF extraction and retain only verified line labels."""

import argparse
import gzip
import hashlib
import json
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .context_pilot import labels, owner_targets


def align(expected, text):
    """Refuse to guess ownership when text is dropped, reordered, merged or split."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not lines or len(expected) != len(lines):
        return None, "line_count"
    result = []
    for row, line in zip(expected, lines, strict=True):
        if "".join(row["text"].split()) != "".join(line.split()):
            return None, "content_or_order"
        result.append({**row, "text": line})
    return result, "exact" if all(a["text"] == b for a, b in zip(expected, lines, strict=True)) else "spacing"


def roundtrip(doc):
    from backend.extraction import extract_text
    from .pdf_render import render_pdf

    with tempfile.TemporaryDirectory() as temp:
        pdf = Path(temp) / "profile.pdf"
        expected = render_pdf(doc, pdf)
        text = extract_text(pdf, "pdf", 20, 30000)

    # Columns can move whole sections, but each owner's words must remain in order.
    def words(rows):
        grouped = {}
        for row in rows:
            key = (row["section"], row["owner"])
            grouped.setdefault(key, []).extend(row["text"].split())
        return grouped

    if words(expected) != words(doc["lines"]):
        return None, "render_content"
    lines, status = align(expected, text)
    if lines is None:
        return None, status
    extracted = {**doc, "lines": lines}
    labels(extracted)
    owner_targets(extracted)
    if Counter(x["owner"] for x in lines if x["role"] == "start") != Counter(
        x["owner"] for x in doc["lines"] if x["role"] == "start"
    ):
        return None, "render_starts"
    return extracted, status


def generate(output, count, seed, workers):
    import pdfplumber
    import reportlab
    from .pdf_profiles import profiles

    start = time.perf_counter()
    docs = list(profiles(count, seed))
    if not docs or len({d["identity"] for d in docs}) != count:
        raise ValueError("Expected one synthetic profile per identity")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "pairs.jsonl.gz"
    totals = Counter()
    reasons = Counter()
    accepted = Counter()
    digest = hashlib.sha256()
    with ProcessPoolExecutor(max_workers=workers) as pool, gzip.open(path, "wb", compresslevel=1) as stream:
        for doc, (extracted, status) in zip(docs, pool.map(roundtrip, docs, chunksize=4), strict=True):
            key = doc["split"] + "/" + doc["family"]
            totals[key] += 1
            reasons[key + "/" + status] += 1
            if extracted is None:
                continue
            accepted[key] += 1
            row = (
                json.dumps({"source": doc, "extracted": extracted}, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode()
            digest.update(row)
            stream.write(row)
    report = {
        "count": count,
        "seed": seed,
        "workers": workers,
        "attempted": totals,
        "accepted": accepted,
        "alignment": reasons,
        "sha256_uncompressed": digest.hexdigest(),
        "pdfplumber": pdfplumber.__version__,
        "reportlab": reportlab.Version,
        "seconds": round(time.perf_counter() - start, 2),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def load_pairs(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    digest = hashlib.sha256()
    rows = {split: [] for split in ("train", "dev", "test")}
    seen = set()
    with gzip.open(folder / "pairs.jsonl.gz", "rb") as stream:
        for raw in stream:
            digest.update(raw)
            pair = json.loads(raw)
            source = pair["source"]
            if source["identity"] in seen or any(
                source[k] != pair["extracted"][k] for k in ("identity", "split", "family", "id")
            ):
                raise ValueError("Mismatched or duplicate profile")
            seen.add(source["identity"])
            rows[source["split"]].append(pair)
    if digest.hexdigest() != manifest["sha256_uncompressed"] or not all(rows.values()):
        raise ValueError("Incomplete PDF dataset")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--count", type=int, default=500)
    cli.add_argument("--seed", type=int, default=81)
    cli.add_argument("--workers", type=int, default=4)
    print(generate(**vars(cli.parse_args())))
