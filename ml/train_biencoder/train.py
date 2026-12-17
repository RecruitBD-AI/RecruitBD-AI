"""Fine-tune a bilingual (EN/BN) bi-encoder on Bangladesh CV-Job triplets using Sentence-Transformers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_BASE_MODEL = "intfloat/multilingual-e5-small"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_biencoder(
    pairs_dir: Path,
    output_dir: Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
) -> Path:
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.losses import MultipleNegativesRankingLoss

    is_e5 = "e5" in base_model.lower()
    q_prefix = "query: " if is_e5 else ""
    p_prefix = "passage: " if is_e5 else ""

    train_rows = load_jsonl(pairs_dir / "train.jsonl")
    val_rows = load_jsonl(pairs_dir / "val.jsonl") if (pairs_dir / "val.jsonl").is_file() else []
    if not train_rows:
        raise ValueError("Training pairs JSONL is empty")

    train_ds = Dataset.from_list(
        [
            {
                "anchor": q_prefix + row["query"],
                "positive": p_prefix + row["positive"],
                "negative": p_prefix + row["negative"],
            }
            for row in train_rows
        ]
    )
    eval_ds = (
        Dataset.from_list(
            [
                {
                    "anchor": q_prefix + row["query"],
                    "positive": p_prefix + row["positive"],
                    "negative": p_prefix + row["negative"],
                }
                for row in val_rows
            ]
        )
        if val_rows
        else None
    )

    model = SentenceTransformer(base_model)
    loss = MultipleNegativesRankingLoss(model)
    output_dir.mkdir(parents=True, exist_ok=True)

    args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        fp16=False,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        load_best_model_at_end=eval_ds is not None,
        logging_steps=20,
        report_to="none",
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        loss=loss,
    )
    trainer.train()
    final_dir = output_dir / "best"
    model.save_pretrained(str(final_dir))
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a bilingual bi-encoder for RecruitBD-AI.")
    parser.add_argument("--pairs-dir", type=Path, default=Path("work/biencoder_pairs"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/biencoder_ckpt"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    best = train_biencoder(
        args.pairs_dir,
        args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
    print(f"Saved fine-tuned bi-encoder checkpoint to {best}")


if __name__ == "__main__":
    main()
