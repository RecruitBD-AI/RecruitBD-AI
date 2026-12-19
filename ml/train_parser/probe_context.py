"""Score private, locally annotated line ranges without writing document text or predictions."""

import argparse
import json
import subprocess
from pathlib import Path

from .context_pilot import ENTRY_SECTIONS, ROLES, SECTIONS, build_head, encode
from .layout import text_digest


def score_ranges(case, sections, roles):
    if len(sections) != case["line_count"] or len(roles) != len(sections):
        raise ValueError("Extraction changed; review annotations before comparing")
    gold = {}
    for section, start, end in case["ranges"]:
        if section not in SECTIONS or not 0 <= start < end <= len(sections):
            raise ValueError("Invalid section range")
        for i in range(start, end):
            if i in gold:
                raise ValueError("Overlapping ranges")
            gold[i] = section
    starts = set(case["starts"])
    if not starts.issubset(gold):
        raise ValueError("Entry starts must be in scored regions")
    found = {i for i in gold if roles[i] == "start"}
    return {
        "lines": len(gold),
        "correct_sections": sum(sections[i] == s for i, s in gold.items()),
        "correct_starts": len(found & starts),
        "predicted_starts": len(found),
        "expected_starts": len(starts),
        "by_section": {s: sum(sections[i] == s for i, t in gold.items() if t == s) for s in sorted(set(gold.values()))},
    }


def score_owners(case, roles, pointers=None):
    """Compare direct links with attaching each continuation to the latest predicted start."""
    starts = set(case["starts"])
    nearest = 0
    anchors = []
    for i, role in enumerate(roles):
        if role == "start":
            nearest = i + 1
        elif role == "heading":
            nearest = 0
        anchors.append(nearest)
    gold = {}
    scored = set()
    for section, start, end in case["ranges"]:
        scored.update(range(start, end))
        if section not in ENTRY_SECTIONS:
            continue
        current = None
        for i in range(start, end):
            if i in starts:
                current = i + 1
            elif current:
                gold[i] = current
    result = {"body_lines": len(gold), "nearest_correct": sum(anchors[i] == v for i, v in gold.items())}
    if pointers is not None:
        found = {i for i in scored if pointers[i] == i + 1}
        result.update(
            pointer_correct=sum(pointers[i] == v for i, v in gold.items()),
            pointer_true_starts=len(found & starts),
            pointer_extra_starts=len(found - starts),
        )
    return result


def probe(args):
    import torch

    case = json.loads(args.annotations.read_text(encoding="utf8"))
    raw = subprocess.check_output(
        [
            str(args.python),
            "-m",
            "backend.extraction",
            str(args.pdf),
            "pdf",
            "--max-pages",
            "20",
            "--max-chars",
            "30000",
        ]
    )
    lines = [line.strip() for line in json.loads(raw)["text"].splitlines() if line.strip()]
    styles = None
    if any(not (folder / "context.pt").is_file() for folder in args.runs):
        raise ValueError("Each run must contain a trained context.pt checkpoint")
    if any((folder / "layout.pt").exists() for folder in args.runs):
        layout = json.loads(subprocess.check_output([str(args.python), "-m", "ml.train_parser.layout", str(args.pdf)]))
        if layout["digest"] != text_digest(lines):
            raise ValueError("PDF layout lines differ from production extraction; check alignment")
        styles = torch.tensor(layout["features"]).unsqueeze(0)
    embeddings = encode(args.checkpoint, lines, "cuda" if torch.cuda.is_available() else "cpu").cpu()
    for folder in args.runs:
        for name in ("line", "context", "layout", "links"):
            if not (folder / f"{name}.pt").exists():
                continue
            head = build_head(embeddings.size(1), name != "line", name == "layout", name == "links")
            head.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
            head.eval()
            for variant in [name, "masked"] if name == "layout" else [name]:
                with torch.no_grad():
                    a, b, *links = head(
                        embeddings.unsqueeze(0), torch.tensor([len(lines)]), styles if variant == "layout" else None
                    )
                sections = [SECTIONS[i] for i in a.argmax(-1)[0].tolist()]
                roles = [ROLES[i] for i in b.argmax(-1)[0].tolist()]
                result = score_ranges(case, sections, roles)
                result.update(score_owners(case, roles, links[0].argmax(-1)[0].tolist() if links else None))
                print(folder.name, variant, json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("python", "pdf", "annotations", "checkpoint"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("runs", type=Path, nargs="+")
    probe(cli.parse_args())
