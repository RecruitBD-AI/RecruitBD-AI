"""Generate a pooled candidate template for labeling CV-job ground-truth relevance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.encoding import ONNXEncoder
from backend.schemas import CV, MatchRequest, Preferences
from backend.snapshots import IndexStore
from eval.baselines import rank_bm25_only, rank_hybrid, rank_semantic_only


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pooled candidate lists for ground-truth annotation.")
    parser.add_argument("--cases", type=Path, default=Path("eval/synthetic_cases.json"))
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--index-dir", type=Path, default=Path("backend/index"))
    parser.add_argument("--pool-per-method", type=int, default=15)
    parser.add_argument("--output", type=Path, default=Path("eval/ground_truth_template.json"))
    args = parser.parse_args()

    encoder = ONNXEncoder(args.model_dir)
    store = IndexStore(args.index_dir, encoder.spec)
    store.initialize()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))

    queries = []
    with store.read() as snapshot:
        jobs_by_id = {job.job_id: job for job in snapshot.jobs}
        for case in cases:
            cv = CV.model_validate(case["cv"])
            prefs = Preferences.model_validate(case.get("preferences", {}))
            request = MatchRequest(cv=cv, preferences=prefs)
            pools = {
                "bm25": rank_bm25_only(request, snapshot, top=args.pool_per_method),
                "semantic": rank_semantic_only(request, snapshot, encoder, top=args.pool_per_method),
                "hybrid": rank_hybrid(request, snapshot, encoder, top=args.pool_per_method),
            }
            judgments = {}
            for method_name, ids in pools.items():
                for job_id in ids:
                    if job_id not in judgments:
                        job = jobs_by_id[job_id]
                        judgments[job_id] = {
                            "_title": job.job_title,
                            "_company": job.company,
                            "_location": job.location,
                            "_skills": job.skills[:12],
                            "_found_by": [],
                            "relevance": 0,
                        }
                    judgments[job_id]["_found_by"].append(method_name)
            queries.append(
                {
                    "name": case["name"],
                    "language": case.get("language", "en"),
                    "cv": cv.model_dump(),
                    "preferences": prefs.model_dump(),
                    "judgments": judgments,
                }
            )

    payload = {
        "_instructions": "Set relevance to 0 (irrelevant), 1 (partial match), or 2 (strong match) for each pooled job.",
        "snapshot_version": store.health(999999)["version"],
        "queries": queries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote annotation template with {len(queries)} queries to {args.output}")


if __name__ == "__main__":
    main()
