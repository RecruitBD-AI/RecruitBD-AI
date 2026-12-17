"""Baseline and production ranking strategies for ablation comparisons."""

from __future__ import annotations

from datetime import date
import numpy as np

from backend.encoding import Encoder, cv_text
from backend.matching import eligible, match
from backend.normalization import bd_today
from backend.schemas import MatchRequest


def rank_bm25_only(request: MatchRequest, snapshot, top: int = 50, today: date | None = None) -> list[str]:
    today = today or bd_today()
    indices = np.array(
        [i for i, job in enumerate(snapshot.jobs) if eligible(job, request.preferences, today)],
        dtype=np.int64,
    )
    if not len(indices):
        return []
    scores = snapshot.lexical.search(cv_text(request.cv))
    order = indices[np.argsort(-scores[indices], kind="stable")[:top]]
    return [snapshot.jobs[i].job_id for i in order]


def rank_semantic_only(
    request: MatchRequest, snapshot, encoder: Encoder, top: int = 50, today: date | None = None
) -> list[str]:
    today = today or bd_today()
    indices = np.array(
        [i for i, job in enumerate(snapshot.jobs) if eligible(job, request.preferences, today)],
        dtype=np.int64,
    )
    if not len(indices):
        return []
    vector, _ = encoder.encode(cv_text(request.cv))
    scores = snapshot.embeddings @ vector
    order = indices[np.argsort(-scores[indices], kind="stable")[:top]]
    return [snapshot.jobs[i].job_id for i in order]


def rank_hybrid(
    request: MatchRequest,
    snapshot,
    encoder: Encoder,
    top: int = 50,
    today: date | None = None,
    reranker=None,
) -> list[str]:
    response = match(request, snapshot, encoder, top=top, today=today, reranker=reranker)
    return [item.job_id for item in response.matches]
