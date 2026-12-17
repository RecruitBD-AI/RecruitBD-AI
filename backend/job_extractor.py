"""Offline job enrichment combining Bangladesh taxonomy rules with an optional distilled student model."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
from typing import Literal

import numpy as np

from .normalization import _load_skills_taxonomy, normalize, skill

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]

SENIORITY_PATTERNS: list[tuple[Seniority, str]] = [
    ("intern", r"(?<!\w)(?:intern|internship|trainee|apprentice|শিক্ষানবিশ)(?!\w)"),
    (
        "lead",
        r"(?<!\w)(?:head of|vp|vice president|director|cto|cfo|ceo|chief|lead|team lead|manager|gm|agm|dgm)(?!\w)",
    ),
    ("senior", r"(?<!\w)(?:senior|sr\.?|principal|staff|specialist|assistant manager|deputy manager)(?!\w)"),
    ("junior", r"(?<!\w)(?:junior|jr\.?|entry[- ]level|fresher|associate|officer|executive)(?!\w)"),
]


def infer_seniority(title: str, required_years: float | None = None) -> Seniority:
    text = normalize(title)
    for level, pattern in SENIORITY_PATTERNS:
        if re.search(pattern, text):
            return level
    if required_years is not None:
        if required_years <= 1.0:
            return "junior"
        if required_years < 5.0:
            return "mid"
        if required_years < 8.0:
            return "senior"
        return "lead"
    return "unknown"


def infer_sector(skills: set[str], title: str = "", description: str = "") -> str:
    _, _, sector_map, _ = _load_skills_taxonomy()
    counts: Counter[str] = Counter()
    for sector, members in sector_map.items():
        hits = len(skills & members)
        if hits:
            counts[sector] += hits * 2
    text = normalize(f"{title} {description}")
    sector_hints = {
        "software_it": ("software", "developer", "programmer", "devops", "frontend", "backend", "full stack", "sqa"),
        "data_ai": ("data scientist", "machine learning", "ai engineer", "data analyst", "data engineer"),
        "banking_finance": ("accountant", "accounts", "audit", "bank", "finance", "credit", "treasury", "vat"),
        "rmg_textiles": ("merchandiser", "garments", "apparel", "textile", "knitting", "dyeing", "sewing", "rmg"),
        "engineering": (
            "civil engineer",
            "electrical engineer",
            "mechanical engineer",
            "substation",
            "autocad",
            "hvac",
        ),
        "sales_marketing_creative": ("sales", "marketing", "brand", "graphic designer", "seo", "business development"),
        "hr_ngo_healthcare_edu": (
            "human resources",
            "hr ",
            "ngo",
            "nurse",
            "doctor",
            "pharmacist",
            "teacher",
            "lecturer",
        ),
    }
    for sector, hints in sector_hints.items():
        for hint in hints:
            if hint in text:
                counts[sector] += 1
    return counts.most_common(1)[0][0] if counts else ""


class StudentJobExtractor:
    """Pure-NumPy linear student model distilled from Gemini teacher labels (zero sklearn dependency)."""

    def __init__(self, artifact_path: Path):
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = data["vocab"]
        self.idf = np.asarray(data["idf"], dtype=np.float32)
        self.skill_labels: list[str] = data["skill_labels"]
        self.skill_coef = np.asarray(data["skill_coef"], dtype=np.float32)
        self.skill_intercept = np.asarray(data["skill_intercept"], dtype=np.float32)
        self.skill_threshold = float(data.get("skill_threshold", 0.5))
        self.sector_labels: list[str] = data.get("sector_labels", [])
        self.sector_coef = np.asarray(data.get("sector_coef", []), dtype=np.float32)
        self.sector_intercept = np.asarray(data.get("sector_intercept", []), dtype=np.float32)

    def _vectorize(self, text: str) -> np.ndarray:
        tokens = normalize(text).split()
        counts: Counter[int] = Counter()
        for i, tok in enumerate(tokens):
            if tok in self.vocab:
                counts[self.vocab[tok]] += 1
            if i + 1 < len(tokens):
                bigram = f"{tok} {tokens[i + 1]}"
                if bigram in self.vocab:
                    counts[self.vocab[bigram]] += 1
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for idx, count in counts.items():
            vec[idx] = (1.0 + math.log(count)) * self.idf[idx]
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def predict(self, text: str) -> tuple[set[str], str]:
        vec = self._vectorize(text)
        skills: set[str] = set()
        if len(self.skill_labels) and self.skill_coef.size:
            logits = np.clip(self.skill_coef @ vec + self.skill_intercept, -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            for label, prob in zip(self.skill_labels, probs.tolist(), strict=True):
                if prob >= self.skill_threshold:
                    canonical = skill(label)
                    if canonical:
                        skills.add(canonical)
        sector = ""
        if len(self.sector_labels) and self.sector_coef.size:
            logits = self.sector_coef @ vec + self.sector_intercept
            sector = self.sector_labels[int(np.argmax(logits))]
        return skills, sector


def extract_job_enrichment(
    *,
    title: str,
    description: str,
    skills: set[str],
    required_years: float | None,
    student: StudentJobExtractor | None = None,
) -> tuple[set[str], str, Seniority]:
    enriched_skills = set(skills)
    sector = ""
    if student is not None:
        pred_skills, pred_sector = student.predict(f"{title}\n{description}")
        enriched_skills |= pred_skills
        sector = pred_sector
    if not sector:
        sector = infer_sector(enriched_skills, title, description)
    seniority = infer_seniority(title, required_years)
    return enriched_skills, sector, seniority
