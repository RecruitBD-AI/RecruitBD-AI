"""Train a LightGBM LambdaRank reranker on labeled CV-job judgments and export to ONNX."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from backend.encoding import ONNXEncoder, cv_text, file_sha256
from backend.features import FEATURE_NAMES, extract_features
from backend.normalization import bd_today
from backend.schemas import CV, Preferences
from backend.snapshots import IndexStore
from eval.metrics import ndcg_at_k


def build_feature_dataset(ground_truth_path: Path, model_dir: Path, index_dir: Path, as_of: date | None = None):
    today = as_of or bd_today()
    payload = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    encoder = ONNXEncoder(model_dir)
    store = IndexStore(index_dir, encoder.spec)
    store.initialize()

    x_rows, y_rows, groups, qids = [], [], [], []
    with store.read() as snapshot:
        id_to_idx = {job.job_id: i for i, job in enumerate(snapshot.jobs)}
        for q_idx, entry in enumerate(payload.get("queries", [])):
            cv = CV.model_validate(entry["cv"])
            _ = Preferences.model_validate(entry.get("preferences", {}))
            judgments = entry.get("judgments", {})
            valid_pairs = [
                (id_to_idx[str(jid)], int(info["relevance"] if isinstance(info, dict) else info))
                for jid, info in judgments.items()
                if str(jid) in id_to_idx
            ]
            if len(valid_pairs) < 2 or not any(rel > 0 for _, rel in valid_pairs):
                continue
            vector, _ = encoder.encode(cv_text(cv))
            semantic = snapshot.embeddings @ vector
            lexical = snapshot.lexical.search(cv_text(cv))
            if lexical.max() > 0:
                lexical = lexical / lexical.max()
            sem_order = np.argsort(-semantic, kind="stable")
            lex_order = np.argsort(-lexical, kind="stable")
            sem_rank = {int(idx): rank for rank, idx in enumerate(sem_order.tolist(), start=1)}
            lex_rank = {int(idx): rank for rank, idx in enumerate(lex_order.tolist(), start=1)}
            for idx, rel in valid_pairs:
                x_rows.append(
                    extract_features(
                        cv,
                        snapshot.jobs[idx],
                        semantic=float(semantic[idx]),
                        lexical=float(lexical[idx]),
                        semantic_rank=sem_rank[idx],
                        lexical_rank=lex_rank[idx],
                        today=today,
                    )
                )
                y_rows.append(rel)
                qids.append(q_idx)
            groups.append(len(valid_pairs))
    if not groups:
        raise ValueError("No valid labeled queries found matching the active snapshot")
    return (
        np.vstack(x_rows).astype(np.float32),
        np.array(y_rows, dtype=np.int32),
        np.array(groups, dtype=np.int32),
        np.array(qids, dtype=np.int32),
    )


def fit_platt_calibration(raw_scores: np.ndarray, binary_labels: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    if len(set(binary_labels.tolist())) < 2:
        return 1.0, 0.0
    clf = LogisticRegression(C=1.0)
    clf.fit(raw_scores.reshape(-1, 1), binary_labels)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def train_and_export(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    qids: np.ndarray,
    output_dir: Path,
    n_splits: int = 5,
) -> dict:
    import lightgbm as lgb
    import onnxmltools
    from onnxmltools.convert.common.data_types import FloatTensorType
    from sklearn.model_selection import GroupKFold

    unique_queries = len(groups)
    splits = min(n_splits, unique_queries)
    oof_preds = np.zeros(len(y), dtype=np.float64)
    cv_ndcgs = []

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [5, 10],
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 10,
        "n_estimators": 150,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
        "verbose": -1,
    }

    if splits >= 2:
        gkf = GroupKFold(n_splits=splits)
        for train_idx, val_idx in gkf.split(x, y, groups=qids):
            _, train_counts = np.unique(qids[train_idx], return_counts=True)
            model = lgb.LGBMRanker(**params)
            model.fit(x[train_idx], y[train_idx], group=train_counts)
            preds = model.predict(x[val_idx])
            oof_preds[val_idx] = preds
            for q in np.unique(qids[val_idx]):
                mask = qids[val_idx] == q
                order = np.argsort(-preds[mask])
                rel_map = {str(i): int(r) for i, r in enumerate(y[val_idx][mask])}
                ranked = [str(i) for i in order.tolist()]
                cv_ndcgs.append(ndcg_at_k(ranked, rel_map, 10))

    final_model = lgb.LGBMRanker(**params)
    final_model.fit(x, y, group=groups)
    if splits < 2:
        oof_preds = final_model.predict(x)

    scale, bias = fit_platt_calibration(oof_preds, (y >= 1).astype(np.int32))
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_model = onnxmltools.convert_lightgbm(
        final_model.booster_,
        initial_types=[("features", FloatTensorType([None, len(FEATURE_NAMES)]))],
        target_opset=15,
    )
    onnx_path = output_dir / "ranker.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())

    importances = {
        name: int(score) for name, score in zip(FEATURE_NAMES, final_model.feature_importances_, strict=True)
    }
    meta = {
        "version": "ltr-v2",
        "sha256": file_sha256(onnx_path),
        "feature_names": list(FEATURE_NAMES),
        "calibration_scale": round(scale, 6),
        "calibration_bias": round(bias, 6),
        "cv_ndcg_at_10": round(float(np.mean(cv_ndcgs)), 4) if cv_ndcgs else None,
        "queries_trained": int(unique_queries),
        "rows_trained": int(len(y)),
        "feature_importances": dict(sorted(importances.items(), key=lambda kv: -kv[1])),
    }
    (output_dir / "ranker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM LambdaRank reranker and export ONNX.")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--index-dir", type=Path, default=Path("backend/index"))
    parser.add_argument("--output-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--as-of", type=date.fromisoformat, default=None)
    args = parser.parse_args()
    x, y, groups, qids = build_feature_dataset(args.ground_truth, args.model_dir, args.index_dir, args.as_of)
    meta = train_and_export(x, y, groups, qids, args.output_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
