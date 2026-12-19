"""Compare exported parser bundles on unfamiliar lines and complete CVs without writing CV text."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from backend.extraction import extract_text
from backend.local_parser import ONNXCVParser
from eval.cv_parse_eval import score_parsed_cv

# Independent of the training templates. The dual-head label set uses OTHER for standalone links.
PROBES = {
    "PROJECT_HEADER": [
        "WATER QUALITY MONITOR",
        "StudioBoard 2.0",
        "Mosaic - Desktop Drawing Application",
        "• Compass - a mobile app for hikers: Offers offline route planning.",
        "গ্রন্থাগার ব্যবস্থাপনা",
        "Pocket Budget | Expense tracker",
    ],
    "EXP_BODY": [
        "A booking service for doctors and patients.",
        "notifications, account preferences, and offline access.",
        "• Prevented duplicate writes with a unique constraint.",
        "for secure storage of credentials.",
        "Added continuous integration and end-to-end tests.",
        "গ্রাহকদের জন্য নতুন সেবা চালু করেছি।",
    ],
    "OTHER": [
        "github.com/example/client | github.com/example/server",
        "https://gitlab.com/team/board",
        "Source: Link",
        "Site: Link",
        "• Repository: calendar",
        "Live demo: https://example.org",
    ],
    "SKILL_LINE": [
        "Tech: Python, FastAPI, SQL Server",
        "Kotlin, SQLite, Compose, Gradle",
        "− Tools & Languages used: Java, Swing",
        "• Databases: MySQL, Redis",
        "Frontend: TypeScript, Vue.js, Tailwind CSS",
        "দক্ষতা: হিসাবরক্ষণ, এক্সেল",
    ],
    "EXP_HEADER": [
        "Mobile Engineer, Example Ltd Sep 2022 – Present Remote",
        "Junior Designer at Studio North (2021 - 2023)",
        "Data Analyst | Analytics Corp | Feb 2020 – Oct 2021",
        "Marketing Intern, Sample Media Jan 2019 – Apr 2019",
        "সহকারী শিক্ষক, উদাহরণ স্কুল (২০২০ - বর্তমান)",
        "Consultant — River Systems — 2018 to 2020",
    ],
}


def benchmark(path, fixtures, documents, repeats, dynamic_padding=False):
    parser = ONNXCVParser(path, threads=2)
    if dynamic_padding:
        pad_id = parser.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("Dynamic padding comparison requires a tokenizer with <pad>")
        parser.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
    probes = [(line, label) for label, lines in PROBES.items() for line in lines]
    predictions = parser.predict_lines([line for line, _ in probes])
    correct = {role: 0 for role in PROBES}
    for (_, gold), (role, _) in zip(probes, predictions, strict=True):
        correct[gold] += int(role == gold)
    scores = []
    for fixture in fixtures:
        cv, _ = parser.parse_with_confidence(fixture["raw_text"])
        scores.append(score_parsed_cv(cv, fixture))
    times = []
    counts = []
    for i in range(repeats):
        for text in documents:
            start = perf_counter()
            cv, _ = parser.parse_with_confidence(text)
            times.append((perf_counter() - start) * 1000)
            if i == 0:
                projects = [e for e in cv.experience if e.type == "project"]
                counts.append([len(projects), len(cv.experience) - len(projects), len(cv.education)])
    failed = [
        s["name"]
        for s in scores
        if not (s["project_count_ok"] and s["experience_count_ok"] and s["education_count_ok"])
    ]
    return {
        "bundle": path.name,
        "dynamic_padding": dynamic_padding,
        "onnx_mib": round(sum(p.stat().st_size for p in path.glob("*.onnx")) / 2**20, 2),
        "probe_correct": correct,
        "total_correct": sum(correct.values()),
        "total_probes": len(probes),
        "fixture_skill_f1": round(sum(s["skill_f1"] for s in scores) / len(scores), 4),
        "fixture_count_passes": len(scores) - len(failed),
        "fixture_count_failures": failed,
        "project_job_education_counts": counts,
        "median_cpu_ms": round(median(times), 1),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundles", nargs="+", type=Path)
    cli.add_argument("--pdf", action="append", default=[], type=Path)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--dynamic-padding", action="store_true", help="Use per-batch length and tokenizer <pad> ID.")
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("repeats must be positive")
    fixtures = json.loads(Path("eval/cv_fixtures/fixtures.json").read_text(encoding="utf-8"))
    documents = [extract_text(p, "pdf", 20, 30000) for p in args.pdf] or [f["raw_text"] for f in fixtures]
    results = [benchmark(path, fixtures, documents, args.repeats, args.dynamic_padding) for path in args.bundles]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
