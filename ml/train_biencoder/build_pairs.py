"""Build leakage-controlled EN/BN/Banglish (CV, Positive Job, Hard Negative Job) contrastive pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

from backend.encoding import job_text
from backend.indexer import normalize_rows
from backend.matching import BM25
from backend.normalization import bd_today
from backend.schemas import Job


def _company_split(company: str, seed: str = "recruitbd-v2") -> str:
    digest = hashlib.sha256(f"{seed}:{company.strip().casefold()}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def synthesize_cv_variants(job: Job, rng: random.Random) -> list[tuple[str, str]]:
    """Create realistic English, Bangla, and code-switched Banglish CV queries from a normalized job."""
    skills = list(job.skills)
    rng.shuffle(skills)
    # Drop 20-40% of listed skills so the bi-encoder learns semantic generalization, not exact copying.
    keep_count = max(1, int(len(skills) * rng.uniform(0.55, 0.85))) if skills else 0
    picked = skills[:keep_count]
    years_str = f"{max(1, int(job.required_years))} years" if job.required_years else "relevant"
    edu = job.education_requirements[:120] or ("Bachelor degree" if (job.degree_level or 0) >= 4 else "")
    loc = job.location or "Dhaka"

    en_query = (
        f"Skills: {', '.join(picked)}\n"
        f"Experienced candidate seeking {job.job_title} role in {loc} with {years_str} experience.\n"
        f"Education: {edu}"
    ).strip()

    bn_query = (
        f"দক্ষতা: {', '.join(picked)}\nঅবস্থান: {loc}। পদবি: {job.job_title} হিসেবে কাজের অভিজ্ঞতা রয়েছে।\nশিক্ষাগত যোগ্যতা: {edu}"
    ).strip()

    banglish_query = (
        f"Role: {job.job_title} ({loc}). Skills: {', '.join(picked)}. "
        f"কাজের অভিজ্ঞতা: {years_str}. Sector: {job.sector or 'general'}."
    ).strip()

    return [("en", en_query), ("bn", bn_query), ("banglish", banglish_query)]


def build_pairs(csv_path: Path, output_dir: Path, seed: int = 42, negatives_per_pair: int = 1) -> dict:
    rng = random.Random(seed)
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs, _ = normalize_rows(rows, bd_today())
    if len(jobs) < 5:
        raise ValueError("Need at least 5 active jobs in CSV to construct contrastive pairs")

    corpus_texts = [job_text(job) for job in jobs]
    bm25 = BM25(corpus_texts)
    by_sector: dict[str, list[int]] = {}
    for idx, job in enumerate(jobs):
        by_sector.setdefault(job.sector or "other", []).append(idx)

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for idx, job in enumerate(jobs):
        split = _company_split(job.company or job.job_id)
        pos_text = corpus_texts[idx]
        # Mine lexical hard negatives: high BM25 overlap with a different job title / skill set.
        bm25_scores = bm25.search(f"{job.job_title} {' '.join(job.skills)}")
        ranked = sorted(range(len(jobs)), key=lambda j: -float(bm25_scores[j]))
        hard_negs = [j for j in ranked if j != idx and jobs[j].job_title.casefold() != job.job_title.casefold()][:10]
        if not hard_negs:
            hard_negs = [j for j in range(len(jobs)) if j != idx]
        for lang, query in synthesize_cv_variants(job, rng):
            chosen_negs = rng.sample(hard_negs, k=min(negatives_per_pair, len(hard_negs)))
            for neg_idx in chosen_negs:
                splits[split].append(
                    {
                        "job_id": job.job_id,
                        "language": lang,
                        "sector": job.sector,
                        "query": query,
                        "positive": pos_text,
                        "negative": corpus_texts[neg_idx],
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split_name, items in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        counts[split_name] = len(items)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-controlled EN/BN contrastive pairs for bi-encoder.")
    parser.add_argument("--csv", type=Path, default=Path("backend/data/jobs.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/biencoder_pairs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    counts = build_pairs(args.csv, args.output_dir, seed=args.seed)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
