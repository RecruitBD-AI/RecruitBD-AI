"""Offline calibration of frozen section and entry-start predictions on disjoint documents."""

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .context_pilot import ROLES, SECTIONS, build_head, encode, labels, load_split
from .layout import text_digest
from .annotation_qa import validate_case


def log_probs(logits, temperature):
    shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def fit_temperature(logits, target):
    """Bounded scalar search for minimum mean negative log likelihood."""
    if not len(target) or len(logits) != len(target) or not np.isfinite(logits).all():
        raise ValueError("Need finite, aligned calibration examples")
    rows = np.arange(len(target))
    grid = np.geomspace(0.25, 8, 61)
    return float(min(grid, key=lambda t: -log_probs(logits, t)[rows, target].mean()))


def summary(logits, target, temperature):
    lp = log_probs(logits, temperature)
    probs = np.exp(lp)
    # Argmax before scaling keeps the decision fixed, including exact ties.
    chosen = logits.argmax(axis=1)
    correct = chosen == target
    conf = probs.max(axis=1)
    bins = np.minimum(9, (conf * 10).astype(int))
    ece = np.abs(np.bincount(bins, weights=conf - correct)).sum() / len(target)
    high = conf >= 0.95
    rows = np.arange(len(target))
    return {
        "lines": len(target),
        "correct": int(correct.sum()),
        "nll": round(float(-lp[rows, target].mean()), 5),
        "ece": round(float(ece), 5),
        "brier": round(float((np.square(probs).sum(axis=1) - 2 * probs[rows, target] + 1).mean()), 5),
        "accepted": int(high.sum()),
        "accepted_errors": int((high & ~correct).sum()),
        "errors_sent_to_review": int((~high & ~correct).sum()),
    }


def binary_start(role_logits):
    """Compare start versus the combined probability of heading and body."""
    start = ROLES.index("start")
    other = np.delete(role_logits, start, axis=1)
    return np.column_stack([np.logaddexp.reduce(other, axis=1), role_logits[:, start]])


def private_document(python, pdf, annotations):
    case = json.loads(annotations.read_text(encoding="utf8"))
    raw = subprocess.check_output(
        [str(python), "-m", "backend.extraction", str(pdf), "pdf", "--max-pages", "20", "--max-chars", "30000"],
        timeout=30,
    )
    lines = [line.strip() for line in json.loads(raw)["text"].splitlines() if line.strip()]
    validate_case(case)
    if case["line_count"] != len(lines) or case["digest"] != text_digest(lines):
        raise ValueError("Annotation digest does not match extraction")
    targets = np.full((len(lines), 2), -1, dtype=int)
    for name, start, end in case["ranges"]:
        targets[start:end] = [SECTIONS.index(name), 0]
    targets[case["starts"], 1] = 1
    if not case["ranges"]:
        raise ValueError("No annotated ranges")
    return lines, targets


def examples(docs):
    for doc in docs:
        y = np.array(labels(doc))
        y[:, 1] = y[:, 1] == ROLES.index("start")
        yield [line["text"] for line in doc["lines"]], y


def review_comparison(logits, target, peers):
    """Hold the primary decisions and raw 95% acceptance count fixed, then rank by peer support."""
    primary = np.exp(log_probs(logits, 1))
    chosen = logits.argmax(axis=1)
    rows = np.arange(len(target))
    confidence = primary[rows, chosen]
    support = np.mean([confidence] + [np.exp(log_probs(p, 1))[rows, chosen] for p in peers], axis=0)
    accepted = int((confidence >= 0.95).sum())
    selected = np.argsort(-support, kind="stable")[:accepted]
    return {"accepted": accepted, "accepted_errors": int((chosen[selected] != target[selected]).sum())}


def predict(groups, checkpoint, models, device):
    import torch

    texts = sorted({text for rows in groups.values() for lines, _ in rows for text in lines}, key=lambda s: (len(s), s))
    ids = {text: i for i, text in enumerate(texts)}
    vectors = encode(checkpoint, texts, device).to(device)
    outputs = {}
    for name, weights in models.items():
        head = build_head(vectors.size(1), name != "line", links=name == "links")
        head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        head.eval().to(device)
        outputs[name] = classify(head, groups, vectors, ids, device)
    return outputs


def classify(head, groups, vectors, ids, device):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    predictions = {}
    with torch.no_grad():
        for name, rows in groups.items():
            scores = []
            for i in range(0, len(rows), 64):
                batch = rows[i : i + 64]
                indices = [torch.tensor([ids[t] for t in lines]) for lines, _ in batch]
                lengths = torch.tensor([len(x) for x in indices])
                sections, roles, *_ = head(vectors[pad_sequence(indices, batch_first=True).to(device)], lengths)
                mask = torch.arange(sections.size(1))[None, :] < lengths[:, None]
                scores.append((sections[mask].cpu().numpy(), roles[mask].cpu().numpy()))
            y = np.concatenate([target for _, target in rows])
            keep = y[:, 0] >= 0
            section, role = (np.concatenate(items)[keep] for items in zip(*scores, strict=True))
            predictions[name] = {
                "section": (section.astype(float), y[keep, 0]),
                "start": (binary_start(role.astype(float)), y[keep, 1]),
            }
    return predictions


def run(args):
    import torch
    from .challenge import documents

    start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Original pilot used the first 400 dev and test views for model selection/reporting.
    calibration = load_split(args.data, "dev", 800)[400:]
    test = load_split(args.data, "test", 800)[400:]
    if (
        len(calibration) != 400
        or len(test) != 400
        or {d["identity"] for d in calibration} & {d["identity"] for d in test}
    ):
        raise ValueError("Expected distinct V3.2 calibration and test identities")
    groups = {
        "fit": list(examples(calibration)),
        "test": list(examples(test)),
        "challenge": list(examples(documents(189, 119))),
    }
    models = {"context": args.weights}
    if args.peers:
        models.update(zip(("line", "links"), args.peers, strict=True))
    outputs = predict(groups, args.checkpoint, models, device)
    pred = outputs.pop("context")
    temperatures = {k: fit_temperature(*v) for k, v in pred.pop("fit").items()}
    if args.private:
        private = {
            f"private_{idx}": [private_document(args.python, pdf, annotations)]
            for idx, (pdf, annotations) in enumerate(args.private, 1)
        }
        private_results = predict(private, args.checkpoint, models, device)
        pred.update(private_results.pop("context"))
        for name, results in private_results.items():
            outputs[name].update(results)
        groups.update(private)
    report = {
        "temperatures": temperatures,
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "peers_sha256": {k: hashlib.sha256(models[k].read_bytes()).hexdigest() for k in outputs},
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "documents": {name: len(rows) for name, rows in groups.items()},
        "scores": {},
    }
    for name, tasks in pred.items():
        report["scores"][name] = {}
        for task, (logits, y) in tasks.items():
            stats = {key: summary(logits, y, t) for key, t in [("raw", 1), ("scaled", temperatures[task])]}
            if outputs:
                stats["peer_review"] = review_comparison(logits, y, [peer[name][task][0] for peer in outputs.values()])
            report["scores"][name][task] = stats
            print(name, task, stats)
    report["seconds"] = round(time.perf_counter() - start, 2)
    if device == "cuda":
        report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("data", "weights", "checkpoint", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--python", type=Path, default=Path(".venv/Scripts/python.exe"))
    cli.add_argument("--peers", type=Path, nargs=2, metavar=("LINE", "LINKS"))
    cli.add_argument("--private", type=Path, nargs=2, action="append", default=[], metavar=("PDF", "ANNOTATIONS"))
    run(cli.parse_args())
