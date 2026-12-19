"""Shared training and inference features for project section reconstruction."""

from functools import cache
from pathlib import Path
import re

import numpy as np

MODEL = Path(__file__).with_name("project_roles.onnx")
ROLES = ("title", "body", "stack", "continuation", "link")
BULLET = re.compile(r"^[•▪◦‣●○■□−\-*]\s+")
LINK = re.compile(
    r"^(?:(?:repositor(?:y|ies)|github|gitlab|live\s+demo|demo|links?|url|source(?: code)?|site|website)\s*:"
    r"|https?://|www\.|(?:github\.com|gitlab\.com|bitbucket\.org)/)",
    re.I,
)
STACK = re.compile(
    r"^(?:tech(?:nologies)?(?:\s+stack)?|stack|tools(?:\s*&\s*languages)?|research\s+tools|built with|প্রযুক্তি)(?:\s+used)?\s*:\s*",
    re.I,
)
SEPARATOR = re.compile(r"\s+[-–—|]\s+")


def _features(raw: str) -> list[float]:
    text = BULLET.sub("", raw).strip()
    words = text.split()
    count = max(1, len(words))
    return [
        bool(raw),
        raw != text,
        bool(LINK.match(text)),
        bool(STACK.match(text)),
        bool(SEPARATOR.search(text)),
        ": " in text,
        text.isupper(),
        text[:1].islower(),
        text.endswith((".", "!", "?", "।")),
        text.endswith((",", ";")),
        min(text.count(","), 4) / 4,
        min(count, 20) / 20,
        min(len(text), 120) / 120,
        sum(w[0].isupper() for w in words) / count,
        any(c.isdigit() for c in text),
        any("\u0980" <= c <= "\u09ff" for c in text),
        bool(re.search(r"\b(?:and|the|for|with|using|to|from|of|in|a|an|ও|এবং)\b", text, re.I)),
        bool(
            re.match(
                r"^(?:built|implemented|integrated|developed|created|added|led|designed|managed|used)\b", text, re.I
            )
        ),
    ]


def windows(lines: list[str]) -> np.ndarray:
    rows = [_features(line) for line in ["", *lines, ""]]
    return np.asarray([a + b + c for a, b, c in zip(rows, rows[1:], rows[2:], strict=False)], dtype=np.float32)


@cache
def _session():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def predict_roles(lines: list[str]) -> list[tuple[str, float]]:
    if not lines:
        return []
    scores = _session().run(None, {"lines": windows(lines)})[0]
    return [(ROLES[i], float(row[i])) for row, i in zip(scores, scores.argmax(axis=1), strict=True)]
