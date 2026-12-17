from collections import Counter, defaultdict
from datetime import date
import math

import numpy as np

from .encoding import Encoder, cv_text
from .features import extract_features
from .normalization import (
    bd_today,
    degree_fields,
    degree_level,
    employment_years,
    known_skills,
    location_details,
    location_similarity,
    normalize,
    skill_set,
)
from .schemas import CV, Job, Match, MatchRequest, MatchResponse, Preferences

MISSING_SKILL_PRIOR = 0.30
TITLE_STOPWORDS = {"and", "or", "for", "of", "in", "the", "a", "an", "to", "with", "at", "by", "on"}


def tokens(text: str) -> list[str]:
    return [t.strip(".") for t in normalize(text).split() if len(t.strip(".")) > 1]


class BM25:
    def __init__(self, documents: list[str]):
        self.count = len(documents)
        self.lengths = np.zeros(self.count, dtype=np.float32)
        self.postings = defaultdict(list)
        for i, text in enumerate(documents):
            terms = tokens(text)
            self.lengths[i] = len(terms)
            for term, count in Counter(terms).items():
                self.postings[term].append((i, count))
        self.average = max(float(self.lengths.mean()), 1.0)

    def search(self, query: str) -> np.ndarray:
        scores = np.zeros(self.count, dtype=np.float32)
        for term in list(dict.fromkeys(tokens(query)))[:256]:
            postings = self.postings.get(term, [])
            if not postings:
                continue
            idf = math.log(1 + (self.count - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, frequency in postings:
                denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * self.lengths[i] / self.average)
                scores[i] += idf * frequency * 2.2 / denominator
        return scores


def unified_skills(cv: CV) -> set[str]:
    values = skill_set(cv.skills)
    for entry in cv.experience:
        values |= skill_set(entry.tech) | known_skills(entry.description)
    return values


def title_similarity(cv: CV, job_title: str) -> float | None:
    job_terms = {t for t in tokens(job_title) if t not in TITLE_STOPWORDS}
    if not job_terms:
        return None
    cv_title_text = " ".join([e.title for e in cv.experience if e.title] + [cv.summary])
    cv_terms = {t for t in tokens(cv_title_text) if t not in TITLE_STOPWORDS}
    if not cv_terms:
        return None
    return len(job_terms & cv_terms) / len(job_terms)


def eligible(job: Job, preferences: Preferences, today: date) -> bool:
    if job.deadline < today:
        return False
    if preferences.workplace != "any" and job.workplace != preferences.workplace:
        return False
    if (
        preferences.minimum_salary is not None
        and job.salary_max is not None
        and job.salary_max < preferences.minimum_salary
    ):
        return False
    if preferences.locations and job.workplace != "remote":
        resolved = [location_details(location) for location in preferences.locations]
        wanted_districts = set().union(*(d for d, _, _ in resolved))
        wanted_divisions = set().union(*(v for _, v, _ in resolved))
        wanted_anywhere = any(a for _, _, a in resolved)
        all_resolved = all(bool(d or v or a) for d, v, a in resolved)
        job_districts, job_divisions, job_anywhere = location_details(job.location)
        # An unresolved alternative or nationwide listing remains eligible.
        if all_resolved and not wanted_anywhere and not job_anywhere and (job_districts or job_divisions):
            district_hit = bool(wanted_districts & job_districts)
            division_only_hit = bool(wanted_divisions & job_divisions) and not wanted_districts
            if not (district_hit or division_only_hit):
                return False
    return True


def rank_job(cv: CV, job: Job, semantic: float, lexical: float, today: date) -> Match:
    candidate_skills = unified_skills(cv)
    required_skills = skill_set(job.skills)
    matched = sorted(candidate_skills & required_skills)
    missing = sorted(required_skills - candidate_skills)
    uncertainties = []
    gaps = []
    skills_score = len(matched) / len(required_skills) if required_skills else None
    if not required_skills:
        uncertainties.append("The listing has no reliably extracted skill requirements.")
    if missing:
        uncertainties.append("Missing skills mean no evidence in this profile, not proof of inability.")
    years, duration_warnings = employment_years(cv, today)
    uncertainties += duration_warnings
    experience = None
    if job.required_years is None:
        uncertainties.append("The listing's required experience is unknown.")
    elif job.required_years > 0:
        if years is None:
            uncertainties.append("Candidate employment duration is unknown.")
        else:
            experience = min(years / job.required_years, 1.0)
            if years < job.required_years and not duration_warnings:
                gaps.append(
                    f"Listing requests {job.required_years:g} years; profile shows about {years:g} employment years."
                )
    levels = [level for e in cv.education if (level := degree_level(e.degree)) is not None]
    fields = set().union(*(degree_fields(e.degree) for e in cv.education))
    education = None
    if job.degree_level is not None and levels:
        education = min(max(levels) / job.degree_level, 1.0)
        if max(levels) < job.degree_level:
            gaps.append("The recognized degree level is below the listing's requirement.")
    elif job.degree_level is not None:
        uncertainties.append("Candidate degree level is unknown.")
    if job.degree_fields:
        if fields:
            field_fit = float(bool(fields & set(job.degree_fields)))
            education = field_fit if education is None else (education + field_fit) / 2
            if not field_fit:
                gaps.append("The recognized field of study differs from the listing's requirement.")
        else:
            uncertainties.append("Candidate field of study could not be recognized.")
    location = None
    if job.workplace == "remote":
        location = None  # No office-location constraint, rather than a free bonus.
    elif job.workplace in {"office", "hybrid"}:
        location = location_similarity(cv.location, job.location)
        if location is None:
            uncertainties.append("Location fit could not be established.")
    title_fit = title_similarity(cv, job.job_title)
    components = {
        "skill_match": skills_score,
        "experience_match": experience,
        "education_match": education,
        "semantic_match": float(np.clip(semantic, 0, 1)),
        "keyword_match": float(np.clip(lexical, 0, 1)),
        "title_match": title_fit,
        "location_match": location,
    }
    weights = {
        "skill_match": 0.40,
        "semantic_match": 0.25,
        "keyword_match": 0.10,
        "title_match": 0.05,
        "experience_match": 0.10,
        "education_match": 0.05,
        "location_match": 0.05,
    }
    # Avoid inflating listings with missing skill requirements by keeping skill weight
    # anchored at a conservative prior rather than redistributing 40% to semantic/lexical.
    weighted_sum = 0.0
    available = 0.0
    for key, value in components.items():
        if value is not None:
            weighted_sum += weights[key] * value
            available += weights[key]
        elif key == "skill_match":
            weighted_sum += weights[key] * MISSING_SKILL_PRIOR
            available += weights[key]
    score = weighted_sum / available
    return Match(
        job_id=job.job_id,
        job_title=job.job_title,
        company=job.company,
        location=job.location,
        salary_range=job.salary_range,
        deadline=job.deadline,
        final_score=round(score * 100, 2),
        breakdown={key: round(value * 100, 1) if value is not None else None for key, value in components.items()},
        matched_skills=matched,
        missing_skills=missing,
        uncertainties=list(dict.fromkeys(uncertainties)),
        requirement_gaps=gaps,
    )


def match(
    request: MatchRequest,
    snapshot,
    encoder: Encoder,
    top: int = 10,
    today: date | None = None,
    reranker=None,
) -> MatchResponse:
    today = today or bd_today()
    cv, preferences = request.cv, request.preferences
    if not (
        normalize(cv.summary)
        or skill_set(cv.skills)
        or any(normalize(e.title) or normalize(e.description) or skill_set(e.tech) for e in cv.experience)
        or any(normalize(e.degree) for e in cv.education)
    ):
        raise ValueError("The profile needs skills, experience, education, or a summary.")
    indices = np.array([i for i, job in enumerate(snapshot.jobs) if eligible(job, preferences, today)], dtype=np.int64)
    warnings = []
    unresolved_locations = any(not any(location_details(location)) for location in preferences.locations)
    if unresolved_locations:
        warnings.append("Some requested locations could not be resolved; location filtering was skipped.")
    results = []
    candidate_count = 0
    score_version = "rules-v2"
    if len(indices):
        vector, truncated = encoder.encode(cv_text(cv))
        if vector.shape != (encoder.spec.dimension,):
            raise ValueError("Query embedding shape mismatch")
        if truncated:
            warnings.append("Semantic input exceeded the chunk budget; structured skills still use the full profile.")
        semantic = snapshot.embeddings @ vector
        lexical = snapshot.lexical.search(cv_text(cv))
        if lexical.max() > 0:
            lexical = lexical / lexical.max()
        count = min(len(indices), max(100, top * 2))
        # Rank each retrieval signal separately; their union protects lexical-only candidates.
        semantic_ids = indices[np.argsort(-semantic[indices], kind="stable")[:count]]
        lexical_ids = indices[np.argsort(-lexical[indices], kind="stable")[:count]]
        semantic_rank_map = {int(idx): rank for rank, idx in enumerate(semantic_ids.tolist(), start=1)}
        lexical_rank_map = {int(idx): rank for rank, idx in enumerate(lexical_ids.tolist(), start=1)}
        candidates = sorted(set(semantic_ids.tolist()) | set(lexical_ids.tolist()))
        candidate_count = len(candidates)
        kept_indices = []
        for i in candidates:
            result = rank_job(cv, snapshot.jobs[i], float(semantic[i]), float(lexical[i]), today)
            if preferences.minimum_salary is not None and snapshot.jobs[i].salary_max is None:
                result.uncertainties.append("Salary compatibility is unknown.")
            if (
                preferences.locations
                and (unresolved_locations or not any(location_details(snapshot.jobs[i].location)))
                and snapshot.jobs[i].workplace != "remote"
            ):
                result.uncertainties.append("Requested location could not be verified for this listing.")
            if not preferences.exclude_confirmed_requirement_gaps or not result.requirement_gaps:
                results.append(result)
                kept_indices.append(i)
        if reranker is not None and results:
            default_rank = count + 1
            matrix = np.vstack(
                [
                    extract_features(
                        cv,
                        snapshot.jobs[idx],
                        semantic=float(semantic[idx]),
                        lexical=float(lexical[idx]),
                        semantic_rank=semantic_rank_map.get(idx, default_rank),
                        lexical_rank=lexical_rank_map.get(idx, default_rank),
                        today=today,
                    )
                    for idx in kept_indices
                ]
            )
            ltr_scores = reranker.score_batch(matrix)
            for res, score in zip(results, ltr_scores, strict=True):
                res.final_score = round(float(score), 2)
            score_version = "ltr-v2"
        results.sort(key=lambda r: (-r.final_score, r.job_id))
    return MatchResponse(
        matches=results[:top],
        total_indexed=len(snapshot.jobs),
        total_eligible=len(indices),
        candidates_ranked=candidate_count,
        snapshot_version=snapshot.manifest.build_id,
        score_version=score_version,
        warnings=warnings,
    )
