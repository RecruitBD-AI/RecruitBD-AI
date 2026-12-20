"""Compare paired PDF runs, pooling private document counts before computing ratios."""

import argparse
import json
import statistics
from pathlib import Path

ARMS = ("extracted", "negatives")


def metrics(rows):
    starts = [row["start"] for row in rows]
    hits = sum(s["true_starts"] for s in starts)
    extras = sum(s["false_starts"] for s in starts)
    gold = sum(s["expected_starts"] for s in starts)
    return {
        "start_f1": 2 * hits / (hits + extras + gold) if hits + extras + gold else 0.0,
        "recall": hits / gold if gold else 0.0,
        "precision": hits / (hits + extras) if hits + extras else 0.0,
        "false_starts": extras,
        "section_accuracy": sum(row["section"]["correct"] for row in rows) / sum(s["lines"] for s in starts),
    }


def summarize(report):
    paired = {}
    for key, groups in report.items():
        arm, _, suffix = key.rpartition("_")
        if arm not in ARMS or not suffix.isdigit():
            raise ValueError("Expected extracted_SEED or negatives_SEED")
        pair = paired.setdefault(int(suffix), {})
        if arm in pair:
            raise ValueError("Duplicate seed")
        pair[arm] = groups
    seeds = sorted(paired)
    if not seeds or any(set(pair) != set(ARMS) for pair in paired.values()):
        raise ValueError("Expected matched seeds")
    reference = paired[seeds[0]]["extracted"]
    if not reference or "private" in reference:
        raise ValueError("Expected nonempty, unpooled groups")
    scopes = {name: [name] for name in reference}
    private = [name for name in reference if name.startswith("private_")]
    if private:
        scopes["private"] = private
    per_seed = {}
    for seed in seeds:
        pair = paired[seed]
        if set(pair["negatives"]) != set(pair["extracted"]):
            raise ValueError("group mismatch within pair")
        for groups in pair.values():
            if set(groups) != set(reference):
                raise ValueError("groups must match across seeds")
            for name, row in groups.items():
                start = row["start"]
                expected = reference[name]["start"]
                if (
                    not 0 < start["lines"] == row["section"]["lines"] == expected["lines"]
                    or start["expected_starts"] != expected["expected_starts"]
                ):
                    raise ValueError("denominator mismatch")
        per_seed[str(seed)] = {}
        for scope, names in scopes.items():
            scores = {arm: metrics([pair[arm][n] for n in names]) for arm in ARMS}
            scores["paired_difference"] = {k: scores["negatives"][k] - v for k, v in scores["extracted"].items()}
            per_seed[str(seed)][scope] = scores
    summary = {}
    for scope, arms in per_seed[str(seeds[0])].items():
        summary[scope] = {}
        for arm, values in arms.items():
            summary[scope][arm] = {}
            for key in values:
                sample = [row[scope][arm][key] for row in per_seed.values()]
                summary[scope][arm][key] = {"mean": statistics.fmean(sample), "min": min(sample), "max": max(sample)}
    return {"seeds": seeds, "per_seed": per_seed, "summary": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = summarize(json.loads(args.report.read_text(encoding="utf8")))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
