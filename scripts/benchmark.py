"""Measure latency, ranking quality when labels exist, and process-tree peak RSS."""

import argparse
from contextlib import suppress
import json
from pathlib import Path
import statistics
import threading
import time

import psutil

from backend.encoding import ONNXEncoder
from backend.matching import match
from backend.schemas import CV, MatchRequest
from backend.snapshots import IndexStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("eval/synthetic_cases.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--index-dir", type=Path, default=Path("backend/index"))
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("work/benchmark.json"))
    args = parser.parse_args()
    process = psutil.Process()
    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.05):
            total = process.memory_info().rss
            for child in process.children(recursive=True):
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    total += child.memory_info().rss
            peak[0] = max(peak[0], total)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.perf_counter()
    encoder = ONNXEncoder(args.model_dir)
    store = IndexStore(args.index_dir, encoder.spec)
    store.initialize()
    cold_start = time.perf_counter() - start
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    latencies = []
    quality = []
    for case in cases:
        request = MatchRequest(cv=CV.model_validate(case["cv"]))
        for _ in range(args.repeat):
            start = time.perf_counter()
            with store.read() as snapshot:
                result = match(request, snapshot, encoder, top=10)
            latencies.append((time.perf_counter() - start) * 1000)
        relevant = case.get("relevant_job_ids")
        if relevant:
            grades = case.get("relevance_grades", {str(job_id): 1 for job_id in relevant})
            import math

            returned = [r.job_id for r in result.matches]
            dcg = sum((2 ** grades.get(job_id, 0) - 1) / math.log2(i + 2) for i, job_id in enumerate(returned))
            ideal = sorted(grades.values(), reverse=True)[:10]
            idcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
            quality.append(
                {
                    "case": case["name"],
                    "precision_at_10": len(set(returned) & set(relevant)) / 10,
                    "ndcg_at_10": dcg / idcg if idcg else None,
                }
            )
    stop.set()
    monitor.join()
    ordered = sorted(latencies)
    result = {
        "cold_start_seconds": round(cold_start, 2),
        "p50_match_ms": round(statistics.median(latencies), 2),
        "p95_match_ms": round(ordered[max(0, int(len(ordered) * 0.95) - 1)], 2),
        "peak_process_tree_rss_mb": round(peak[0] / 1024**2, 1),
        "quality": quality,
        "encoder": encoder.spec.model_dump(),
        "note": "Synthetic unlabeled cases are latency probes, not evidence of recommendation accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
