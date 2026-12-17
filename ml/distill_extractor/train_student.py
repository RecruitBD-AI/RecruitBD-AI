"""Train a compact pure-NumPy student job extractor from Gemini teacher JSONL labels."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from backend.normalization import normalize, skill


def train_student(
    labels_jsonl: Path,
    output_path: Path,
    *,
    min_skill_freq: int = 5,
    max_features: int = 8000,
    skill_threshold: float = 0.45,
) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    records = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(records) < 20:
        raise ValueError("Need at least 20 teacher-labeled job postings to train the student extractor")

    texts = [normalize(r["text"]) for r in records]
    skill_counts: Counter[str] = Counter()
    cleaned_skills: list[list[str]] = []
    sectors: list[str] = []
    for r in records:
        label = r["label"]
        items = sorted({s for raw in label.get("skills", []) if (s := skill(raw))})
        cleaned_skills.append(items)
        skill_counts.update(items)
        sectors.append(str(label.get("sector", "other")))

    kept_skills = sorted(s for s, cnt in skill_counts.items() if cnt >= min_skill_freq)
    filtered_skills = [[s for s in row if s in kept_skills] for row in cleaned_skills]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), max_features=max_features, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    x_all = vectorizer.fit_transform(texts)
    mlb = MultiLabelBinarizer(classes=kept_skills)
    y_skills = mlb.fit_transform(filtered_skills)

    indices = list(range(len(records)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    skill_clf = OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=500, class_weight="balanced"))
    skill_clf.fit(x_all[train_idx], y_skills[train_idx])
    val_probs = skill_clf.predict_proba(x_all[val_idx])
    val_preds = (val_probs >= skill_threshold).astype(int)
    skill_micro_f1 = round(float(f1_score(y_skills[val_idx], val_preds, average="micro", zero_division=0)), 4)

    # Retrain on 100% of labeled records for final export.
    skill_clf.fit(x_all, y_skills)
    skill_coef = [[round(float(v), 5) for v in est.coef_[0]] for est in skill_clf.estimators_]
    skill_intercept = [round(float(est.intercept_[0]), 5) for est in skill_clf.estimators_]

    sector_labels = sorted(set(sectors))
    sector_f1 = None
    sector_coef: list[list[float]] = []
    sector_intercept: list[float] = []
    if len(sector_labels) >= 2:
        sec_clf = LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")
        sec_clf.fit(x_all[train_idx], [sectors[i] for i in train_idx])
        sec_pred = sec_clf.predict(x_all[val_idx])
        sector_f1 = round(float(f1_score([sectors[i] for i in val_idx], sec_pred, average="macro", zero_division=0)), 4)
        sec_clf.fit(x_all, sectors)
        sector_labels = list(sec_clf.classes_)
        sector_coef = [[round(float(v), 5) for v in row] for row in sec_clf.coef_]
        sector_intercept = [round(float(v), 5) for v in sec_clf.intercept_]

    artifact = {
        "vocab": {term: int(idx) for term, idx in vectorizer.vocabulary_.items()},
        "idf": [round(float(v), 5) for v in vectorizer.idf_],
        "skill_labels": list(mlb.classes_),
        "skill_coef": skill_coef,
        "skill_intercept": skill_intercept,
        "skill_threshold": skill_threshold,
        "sector_labels": sector_labels,
        "sector_coef": sector_coef,
        "sector_intercept": sector_intercept,
        "metrics": {
            "records": len(records),
            "skills_tracked": len(mlb.classes_),
            "val_skill_micro_f1": skill_micro_f1,
            "val_sector_macro_f1": sector_f1,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact), encoding="utf-8")
    return artifact["metrics"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train distilled pure-NumPy student job extractor.")
    parser.add_argument("--labels", type=Path, default=Path("work/teacher_job_labels.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("work/student_extractor.json"))
    parser.add_argument("--min-skill-freq", type=int, default=5)
    args = parser.parse_args()
    metrics = train_student(args.labels, args.output, min_skill_freq=args.min_skill_freq)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
