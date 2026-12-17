"""Evaluate BM25, semantic-only, hybrid rules-v2, and optional LTR-v2 on labeled CV-job judgments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import time

from backend.encoding import ONNXEncoder
from backend.schemas import CV, MatchRequest, Preferences
from backend.snapshots import IndexStore
from eval.baselines import rank_bm25_only, rank_hybrid, rank_semantic_only
from eval.metrics import aggregate_metrics, evaluate_query


def run_evaluation(
    ground_truth_path: Path,
    model_dir: Path,
    index_dir: Path,
    top: int = 50,
    as_of: date | None = None,
) -> dict:
    payload = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    queries = payload.get("queries", [])
    encoder = ONNXEncoder(model_dir)
    store = IndexStore(index_dir, encoder.spec)
    store.initialize()

    reranker = None
    ranker_path = model_dir / "ranker.onnx"
    if ranker_path.is_file():
        from backend.reranker import ONNXReranker

        reranker = ONNXReranker(model_dir)

    methods: dict[str, list[dict[str, float]]] = defaultdict(list)
    slices: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(lambda: defaultdict(list))
    latencies: dict[str, list[float]] = defaultdict(list)

    with store.read() as snapshot:
        for entry in queries:
            relevance = {
                str(job_id): int(info["relevance"] if isinstance(info, dict) else info)
                for job_id, info in entry.get("judgments", {}).items()
            }
            if not any(grade > 0 for grade in relevance.values()):
                continue
            language = entry.get("language", "en")
            request = MatchRequest(
                cv=CV.model_validate(entry["cv"]),
                preferences=Preferences.model_validate(entry.get("preferences", {})),
            )
            runners = [
                ("BM25-only", lambda: rank_bm25_only(request, snapshot, top=top, today=as_of)),
                ("Semantic-only", lambda: rank_semantic_only(request, snapshot, encoder, top=top, today=as_of)),
                (
                    "Hybrid-Rules-v2",
                    lambda: rank_hybrid(request, snapshot, encoder, top=top, today=as_of, reranker=None),
                ),
            ]
            if reranker is not None:
                runners.append(
                    (
                        "Hybrid-LTR-v2",
                        lambda: rank_hybrid(request, snapshot, encoder, top=top, today=as_of, reranker=reranker),
                    )
                )
            for name, fn in runners:
                start = time.perf_counter()
                ranked = fn()
                latencies[name].append((time.perf_counter() - start) * 1000)
                metrics = evaluate_query(ranked, relevance)
                methods[name].append(metrics)
                slices[language][name].append(metrics)

    summary = {
        name: {
            **aggregate_metrics(rows),
            "queries": len(rows),
            "avg_ms": round(sum(latencies[name]) / max(len(latencies[name]), 1), 2),
        }
        for name, rows in methods.items()
    }
    by_language = {
        lang: {name: aggregate_metrics(rows) for name, rows in lang_methods.items()}
        for lang, lang_methods in slices.items()
    }
    return {
        "encoder": encoder.spec.model_dump(),
        "reranker_loaded": reranker is not None,
        "overall": summary,
        "by_language": by_language,
    }


def format_markdown_table(report: dict) -> str:
    lines = [
        "| Method | Queries | P@5 | P@10 | R@10 | R@50 | NDCG@5 | NDCG@10 | MRR | Avg ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["overall"].items():
        lines.append(
            f"| {name} | {m['queries']} | {m['P@5']:.4f} | {m['P@10']:.4f} | {m['R@10']:.4f} "
            f"| {m['R@50']:.4f} | {m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} | {m['MRR']:.4f} | {m['avg_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IR ablation evaluation on labeled CV-job judgments.")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--index-dir", type=Path, default=Path("backend/index"))
    parser.add_argument("--as-of", type=date.fromisoformat, default=None)
    parser.add_argument("--output", type=Path, default=Path("work/eval_report.json"))
    args = parser.parse_args()
    report = run_evaluation(args.ground_truth, args.model_dir, args.index_dir, as_of=args.as_of)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(format_markdown_table(report))


if __name__ == "__main__":
    main()
