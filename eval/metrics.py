"""Standard IR evaluation metrics with language-slice aggregation."""

from __future__ import annotations

import math
from typing import Iterable


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    return sum(1 for jid in top_k if jid in relevant_ids) / k


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    return sum(1 for jid in ranked_ids[:k] if jid in relevant_ids) / len(relevant_ids)


def mrr(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, jid in enumerate(ranked_ids, start=1):
        if jid in relevant_ids:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_ids: list[str], relevance: dict[str, int], k: int) -> float:
    total = 0.0
    for i, jid in enumerate(ranked_ids[:k]):
        grade = relevance.get(jid, 0)
        if grade > 0:
            total += (2**grade - 1) / math.log2(i + 2)
    return total


def ndcg_at_k(ranked_ids: list[str], relevance: dict[str, int], k: int) -> float:
    ideal_grades = sorted((g for g in relevance.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal_grades))
    if idcg <= 0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance, k) / idcg


def evaluate_query(ranked_ids: list[str], relevance: dict[str, int]) -> dict[str, float]:
    relevant_ids = {jid for jid, grade in relevance.items() if grade >= 1}
    return {
        "P@5": round(precision_at_k(ranked_ids, relevant_ids, 5), 4),
        "P@10": round(precision_at_k(ranked_ids, relevant_ids, 10), 4),
        "R@10": round(recall_at_k(ranked_ids, relevant_ids, 10), 4),
        "R@50": round(recall_at_k(ranked_ids, relevant_ids, 50), 4),
        "NDCG@5": round(ndcg_at_k(ranked_ids, relevance, 5), 4),
        "NDCG@10": round(ndcg_at_k(ranked_ids, relevance, 10), 4),
        "MRR": round(mrr(ranked_ids, relevant_ids), 4),
    }


def aggregate_metrics(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    items = list(rows)
    if not items:
        return {}
    keys = list(items[0].keys())
    return {key: round(sum(row[key] for row in items) / len(items), 4) for key in keys}
