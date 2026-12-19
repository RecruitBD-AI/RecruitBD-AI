"""Score private, locally annotated line ranges without writing document text or predictions."""

import argparse
import json
import subprocess
from pathlib import Path

from .context_pilot import ROLES, SECTIONS, build_head, encode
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
        for name in ("line", "context", "layout"):
            if not (folder / f"{name}.pt").exists():
                continue
            head = build_head(embeddings.size(1), name != "line", name == "layout")
            head.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
            head.eval()
            for variant in [name, "masked"] if name == "layout" else [name]:
                with torch.no_grad():
                    a, b = head(
                        embeddings.unsqueeze(0), torch.tensor([len(lines)]), styles if variant == "layout" else None
                    )
                sections = [SECTIONS[i] for i in a.argmax(-1)[0].tolist()]
                roles = [ROLES[i] for i in b.argmax(-1)[0].tolist()]
                print(folder.name, variant, json.dumps(score_ranges(case, sections, roles)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("python", "pdf", "annotations", "checkpoint"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("runs", type=Path, nargs="+")
    probe(cli.parse_args())
