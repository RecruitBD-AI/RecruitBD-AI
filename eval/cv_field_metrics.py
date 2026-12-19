"""Field-level metrics for annotated CV parser fixtures."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterable

from backend.normalization import normalize, skill_set


def _norm(value: object) -> str:
    return normalize(str(value or ""))


def _phone(value: object) -> str:
    digits = []
    for char in str(value or ""):
        try:
            digits.append(str(unicodedata.digit(char)))
        except (TypeError, ValueError):
            continue
    number = "".join(digits)
    if number.startswith("01") and len(number) == 11:
        return "88" + number
    return number[2:] if number.startswith("00") else number


def _canonical_tech(values: Iterable[object]) -> set[str]:
    return skill_set([str(value) for value in values if value])


def _set_score(actual: Iterable[object], expected: Iterable[object]) -> dict[str, float]:
    predicted, gold = {_norm(v) for v in actual if _norm(v)}, {_norm(v) for v in expected if _norm(v)}
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    hits = len(predicted & gold)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {key: round(value, 4) for key, value in (("precision", precision), ("recall", recall), ("f1", f1))}


def _phone_f1(actual: Iterable[object], expected: Iterable[object]) -> float:
    predicted = Counter(_phone(value) for value in actual if _phone(value))
    gold = Counter(_phone(value) for value in expected if _phone(value))
    if not predicted and not gold:
        return 1.0
    hits = sum((predicted & gold).values())
    precision = hits / sum(predicted.values()) if predicted else 0.0
    recall = hits / sum(gold.values()) if gold else 0.0
    return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0


def _dump(item):
    return item.model_dump() if hasattr(item, "model_dump") else item


def _title(item: dict) -> str:
    return _norm(item.get("title"))


def _match_entries(actual: list[dict], expected: list[dict]) -> list[tuple[dict, dict]]:
    """Greedily pair identical titles, preferring annotated company/date matches."""
    available = set(range(len(actual)))
    pairs = []
    for gold in expected:
        candidates = [index for index in available if _title(actual[index]) == _title(gold)]
        if not candidates:
            continue

        def preference(index):
            candidate = actual[index]
            annotated = [key for key in ("company", "start_date", "end_date") if key in gold]
            return (
                sum(_norm(candidate.get(key)) == _norm(gold[key]) for key in annotated),
                -sum(_norm(candidate.get(key)) != _norm(gold[key]) for key in annotated),
                -index,
            )

        chosen = max(candidates, key=preference)
        available.remove(chosen)
        pairs.append((actual[chosen], gold))
    return pairs


def _f1_from_counts(hits: int, actual_count: int, expected_count: int) -> float:
    if not actual_count and not expected_count:
        return 1.0
    precision = hits / actual_count if actual_count else 0.0
    recall = hits / expected_count if expected_count else 0.0
    return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0


def score_fields(predicted, expected: dict, confidence: float | None = None) -> dict:
    """Score only the explicitly annotated fields."""
    result: dict = {}
    if "contact" in expected:
        contact = expected["contact"]
        checks = {}
        for field in ("name", "location"):
            if field in contact:
                checks[field] = _norm(getattr(predicted, field, "")) == _norm(contact[field])
        if "email" in contact:
            checks["email"] = predicted.email.strip().casefold() == contact["email"].strip().casefold()
        if "phone" in contact:
            checks["phone"] = _phone_f1(getattr(predicted, "phone", []), contact["phone"]) == 1.0
        result["contact"] = checks

    for group in ("employment", "projects"):
        if group not in expected:
            continue
        wanted = expected[group]
        is_project = group == "projects"
        gold = [
            entry
            for entry in wanted
            if (entry.get("type", "project" if is_project else "job") == "project") == is_project
        ]
        actual = [_dump(entry) for entry in predicted.experience if (entry.type == "project") == is_project]
        pairs = _match_entries(actual, gold)
        result[group + "_entry_f1"] = _f1_from_counts(len(pairs), len(actual), len(gold))

        for label, field in (("description", "description"), ("technology", "tech")):
            annotated = [entry for entry in gold if field in entry]
            if not annotated:
                continue
            values = []
            for found, target in pairs:
                if field not in target:
                    continue
                if field == "description":
                    expected_text = _norm(target[field])
                    values.append(float(expected_text in _norm(found.get(field))))
                else:
                    values.append(
                        _set_score(_canonical_tech(found.get(field, [])), _canonical_tech(target[field]))["f1"]
                    )
            result[f"{group}_{label}_match"] = round(sum(values) / len(annotated), 4)

        if group == "employment":
            for field in ("company", "start_date", "end_date"):
                annotated = [entry for entry in gold if field in entry]
                if not annotated:
                    continue
                score = sum(
                    _norm(found.get(field)) == _norm(target[field]) for found, target in pairs if field in target
                )
                result[f"employment_{field}_match"] = round(score / len(annotated), 4)

    for group, items in (("education", predicted.education), ("certificates", predicted.certifications)):
        if group not in expected:
            continue
        gold = expected[group]
        actual = [_dump(item) for item in items]
        if group == "certificates":
            result[group + "_f1"] = _set_score(actual, gold)["f1"]
            continue
        fields = ("degree", "institution", "year")
        for field in fields:
            annotated = [entry[field] for entry in gold if field in entry]
            if annotated:
                result[group + "_" + field + "_match"] = _set_score((entry.get(field) for entry in actual), annotated)[
                    "f1"
                ]
        annotated_rows = [entry for entry in gold if any(field in entry for field in fields)]
        if annotated_rows:
            unused = set(range(len(actual)))
            hits = 0
            for target in annotated_rows:
                target_fields = [field for field in fields if field in target]
                candidate = next(
                    (
                        index
                        for index in sorted(unused)
                        if all(_norm(actual[index].get(field)) == _norm(target[field]) for field in target_fields)
                    ),
                    None,
                )
                if candidate is not None:
                    unused.remove(candidate)
                    hits += 1
            result[group + "_entry_f1"] = _f1_from_counts(hits, len(actual), len(annotated_rows))

    if confidence is not None and "confidence_reliability" in expected:
        target = expected["confidence_reliability"]
        threshold = float(target.get("threshold", 0.5))
        result["confidence"] = round(float(confidence), 4)
        result["confidence_reliable"] = (confidence >= threshold) == bool(target.get("high", True))
    return result
