"""Shared 18-feature extractor used identically in offline LTR training and live serving."""

from __future__ import annotations

from datetime import date
import math

import numpy as np

from .normalization import (
    degree_fields,
    degree_level,
    employment_years,
    known_skills,
    location_similarity,
    normalize,
    skill_sectors,
    skill_set,
)
from .schemas import CV, Job

FEATURE_NAMES: tuple[str, ...] = (
    "semantic_full",
    "bm25_norm",
    "semantic_rrf",
    "bm25_rrf",
    "skill_recall",
    "skill_jaccard",
    "skill_matched_log",
    "skill_missing_log",
    "skill_known",
    "title_sim",
    "title_known",
    "exp_ratio",
    "exp_gap",
    "exp_known",
    "edu_ratio",
    "edu_field_match",
    "location_sim",
    "sector_overlap",
)

TITLE_STOPWORDS = {"and", "or", "for", "of", "in", "the", "a", "an", "to", "with", "at", "by", "on"}


def _tokens(text: str) -> list[str]:
    return [t.strip(".") for t in normalize(text).split() if len(t.strip(".")) > 1]


def _unified_skills(cv: CV) -> set[str]:
    values = skill_set(cv.skills)
    for entry in cv.experience:
        values |= skill_set(entry.tech) | known_skills(entry.description)
    return values


def _title_similarity(cv: CV, job_title: str) -> float | None:
    job_terms = {t for t in _tokens(job_title) if t not in TITLE_STOPWORDS}
    if not job_terms:
        return None
    cv_title_text = " ".join([e.title for e in cv.experience if e.title] + [cv.summary])
    cv_terms = {t for t in _tokens(cv_title_text) if t not in TITLE_STOPWORDS}
    if not cv_terms:
        return None
    return len(job_terms & cv_terms) / len(job_terms)


def extract_features(
    cv: CV,
    job: Job,
    *,
    semantic: float,
    lexical: float,
    semantic_rank: int,
    lexical_rank: int,
    today: date,
) -> np.ndarray:
    """Compute a deterministic float32 feature vector with zero NaNs for (CV, Job)."""
    candidate_skills = _unified_skills(cv)
    required_skills = skill_set(job.skills)
    matched = candidate_skills & required_skills
    missing = required_skills - candidate_skills
    union = candidate_skills | required_skills

    skill_known = 1.0 if required_skills else 0.0
    skill_recall = len(matched) / len(required_skills) if required_skills else 0.0
    skill_jaccard = len(matched) / len(union) if (required_skills and union) else 0.0

    title_sim = _title_similarity(cv, job.job_title)
    title_known = 1.0 if title_sim is not None else 0.0

    years, _ = employment_years(cv, today)
    if job.required_years is not None and job.required_years > 0 and years is not None:
        exp_known = 1.0
        exp_ratio = min(years / job.required_years, 1.5)
        exp_gap = max(job.required_years - years, 0.0)
    elif job.required_years == 0.0:
        exp_known = 1.0
        exp_ratio = 1.0
        exp_gap = 0.0
    else:
        exp_known = 0.0
        exp_ratio = 0.0
        exp_gap = 0.0

    levels = [lvl for e in cv.education if (lvl := degree_level(e.degree)) is not None]
    fields = set().union(*(degree_fields(e.degree) for e in cv.education)) if cv.education else set()
    edu_ratio = min(max(levels) / job.degree_level, 1.25) if (job.degree_level and levels) else 0.0
    edu_field_match = 1.0 if (job.degree_fields and fields and (fields & set(job.degree_fields))) else 0.0

    if job.workplace == "remote":
        loc_sim = 0.8
    else:
        raw_loc = location_similarity(cv.location, job.location)
        loc_sim = raw_loc if raw_loc is not None else 0.5

    cand_sectors = skill_sectors(candidate_skills)
    job_sectors = skill_sectors(required_skills)
    if getattr(job, "sector", ""):
        job_sectors = job_sectors | {job.sector}
    sector_union = cand_sectors | job_sectors
    sector_overlap = len(cand_sectors & job_sectors) / len(sector_union) if sector_union else 0.0

    return np.array(
        [
            float(np.clip(semantic, 0.0, 1.0)),
            float(np.clip(lexical, 0.0, 1.0)),
            1.0 / (60.0 + max(semantic_rank, 1)),
            1.0 / (60.0 + max(lexical_rank, 1)),
            skill_recall,
            skill_jaccard,
            math.log1p(len(matched)),
            math.log1p(len(missing)),
            skill_known,
            title_sim if title_sim is not None else 0.0,
            title_known,
            exp_ratio,
            exp_gap,
            exp_known,
            edu_ratio,
            edu_field_match,
            loc_sim,
            sector_overlap,
        ],
        dtype=np.float32,
    )
