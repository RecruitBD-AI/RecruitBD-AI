"""Compare new profile prose and PDF round trips at a fixed training document budget."""

import argparse
import json
from pathlib import Path

from .calibration import examples, predict, private_document, summary
from .challenge import documents as challenge_docs
from .context_pilot import load_split, train
from .pdf_dataset import load_pairs
from .variation import training_view
from .negative_views import add_negatives


def training_mix(base, pairs, view):
    if view not in {"source", "extracted"} or any(p[view]["split"] != "train" for p in pairs):
        raise ValueError("Only training profiles can enter the mix")
    slots = [i for i, d in enumerate(base) if d["language"] == "en" and d["split"] == "train"]
    if not pairs or len(slots) < len(pairs):
        raise ValueError("PDF training set must fit the available English slots")
    mixed = list(base)
    for slot, pair in zip(slots, pairs):
        mixed[slot] = pair[view]
    return mixed


def score(groups, args, models):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    outcomes = predict(groups, args.checkpoint, models, device)
    report = {}
    for model, prediction in outcomes.items():
        report[model] = {}
        for group, tasks in prediction.items():
            result = {}
            for task, (logits, y) in tasks.items():
                stats = summary(logits, y, 1.0)
                if task == "start":
                    positive = logits.argmax(axis=1) == 1
                    stats.update(
                        true_starts=int((positive & (y == 1)).sum()),
                        false_starts=int((positive & (y == 0)).sum()),
                        expected_starts=int(y.sum()),
                    )
                result[task] = stats
            report[model][group] = result
    return report


def run(args):
    pairs = load_pairs(args.pdf_data)
    base = load_split(args.data, "train", 2400)
    base = [training_view(d, 42) if d["id"].endswith("-1") else d for d in base]
    if len(base) != 2400:
        raise ValueError("Expected original V3.2 pilot dataset")
    models = {"control": args.control}
    for view in ("source", "extracted", "negatives") if args.negatives else ("source", "extracted"):
        models[view] = args.output / view / "context.pt"
        if args.score_only or (args.negatives and view != "negatives"):
            continue
        train_args = argparse.Namespace(
            output=args.output / view,
            seed=42,
            epochs=8,
            layout=False,
            links=False,
            checkpoint=args.checkpoint,
            data=args.data,
            pdf_data=args.pdf_data,
            view=view,
        )
        docs = {
            "train": training_mix(base, pairs["train"], "extracted" if view == "negatives" else view),
            "dev": load_split(args.data, "dev", 400),
            "test": load_split(args.data, "test", 400),
        }
        if view == "negatives":
            docs["train"] = [add_negatives(d, 42) if d["language"] == "en" else d for d in docs["train"]]
        train(train_args, documents=docs, context_only=True)
    groups = {
        "original": list(examples(load_split(args.data, "test", 800)[400:])),
        "challenge": list(examples(challenge_docs(189, 119))),
        "pdf_test": list(examples(p["extracted"] for p in pairs["test"])),
    }
    report = score(groups, args, models)
    if args.private:
        private = {
            f"private_{idx}": [private_document(args.python, pdf, annotations)]
            for idx, (pdf, annotations) in enumerate(args.private, 1)
        }
        for model, results in score(private, args, models).items():
            report[model].update(results)
    result_file = "negative_comparison.json" if args.negatives else "comparison.json"
    (args.output / result_file).write_text(json.dumps(report, indent=2), encoding="utf8")
    for model, results in report.items():
        for group, stats in results.items():
            section, start = stats["section"], stats["start"]
            print(
                model,
                group,
                "sections",
                section["correct"],
                section["lines"],
                "starts",
                start["true_starts"],
                start["expected_starts"],
                "extra",
                start["false_starts"],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("data", "pdf-data", "checkpoint", "control", "output"):
        cli.add_argument("--" + flag, required=True, type=Path)
    cli.add_argument("--score-only", action="store_true")
    cli.add_argument(
        "--negatives", action="store_true", help="Reuse source and extracted heads and train a distractor variant"
    )
    cli.add_argument("--private", type=Path, nargs=2, action="append", default=[], metavar=("PDF", "ANNOTATIONS"))
    cli.add_argument("--python", type=Path, default=Path(".venv/Scripts/python.exe"))
    run(cli.parse_args())
