"""Evidence checks for local reconstruction. Scores are heuristics, not probabilities."""

from dataclasses import dataclass
import re

from ..normalization import DIGITS, degree_level
from ..project_roles import BULLET, LINK, STACK
from ..schemas import CV
from .contacts import extract_contacts
from .sections import Document


@dataclass(frozen=True)
class Assessment:
    overall: float
    fields: dict[str, float]
    issues: dict[str, str]


def assess(cv: CV, doc: Document) -> Assessment:
    """Only flag absent optional sections when there is evidence they were present."""
    jobs = [entry for entry in cv.experience if entry.type != "project"]
    projects = [entry for entry in cv.experience if entry.type == "project"]
    fields = {
        "name": float(bool(cv.name)),
        "skills": min(len(cv.skills) / 2, 1.0),
        "education": 1.0 if any(degree_level(e.degree) for e in cv.education) else 0.5 if cv.education else 0.0,
        "extraction": 1.0 if doc.content else 0.0,
    }
    for key, values in (("experience", jobs), ("projects", projects), ("certifications", cv.certifications)):
        if values or doc.sections[key]:
            fields[key] = float(bool(values))
    issues = {}
    expected_email, expected_phones = extract_contacts(doc.header, doc.fields)
    for field, value, expected in (("email", cv.email, expected_email), ("phone", cv.phone, expected_phones[:10])):
        if value or expected:
            fields[field] = float(value == expected)
            if value != expected:
                issues[field] = "contact_outside_candidate_header"

    lines = [line for _, line in doc.content]
    # Long, unbroken alphabetic runs on several prose lines signal missing spaces.
    joined = sum(bool(re.search(r"[a-zA-Z]{38,}", line)) for line in lines)
    if joined >= 3 and joined * 6 >= len(lines):
        issues["extraction"] = "joined_words"
    if len(cv.skills) == 100:
        issues["skills"] = "skill_limit_reached"
    elif doc.sections["skills"] and not cv.skills:
        issues["skills"] = "empty_skill_list"
    for key, entries in (("experience", jobs), ("projects", projects)):
        source = doc.sections[key]
        stacks = sum(bool(STACK.match(BULLET.sub("", line))) for line in source)
        if source and not entries:
            issues[key] = "unparsed_section"
        elif any(
            not e.title
            or LINK.match(e.title)
            or e.title.endswith("।")
            or (e.title.endswith(".") and e.title[:1].islower())
            for e in entries
        ):
            issues[key] = "suspect_title"
        elif stacks > sum(bool(e.tech) for e in entries):
            issues[key] = "missing_stack"
        elif (
            key == "experience"
            and any(re.search(r"\b(?:19|20)\d{2}\b", s.translate(DIGITS)) for s in source)
            and not any(e.start_date or e.end_date for e in entries)
        ):
            issues[key] = "missing_dates"
    if doc.sections["education"]:
        if not cv.education:
            issues["education"] = "unparsed_section"
        elif sum(bool(re.search(r"\b(?:19|20)\d{2}\b", s.translate(DIGITS))) for s in doc.sections["education"]) > sum(
            bool(e.year) for e in cv.education
        ) and any(not e.year for e in cv.education):
            issues["education"] = "missing_years"
    if doc.sections["certifications"] and not cv.certifications:
        issues["certifications"] = "unparsed_section"

    # Preserve the original coverage weights for callers using a custom hybrid threshold.
    score = (0.30 if len(cv.skills) >= 2 else 0.18 if cv.skills else 0.0) + 0.20 * fields["education"]
    score += 0.08 * fields["name"] + 0.07 * bool(cv.location or cv.email or cv.phone)
    score += 0.25 * bool(cv.experience) + 0.10 * any(e.start_date for e in cv.experience)
    if len(lines) >= 12 and not cv.experience and not cv.education and len(cv.skills) < 2:
        score *= 0.5
    for key in issues:
        fields[key] = 0.0
    if issues:
        # A missing section or privacy violation must outweigh unrelated populated fields.
        score = min(score, 0.45 if len(issues) == 1 else 0.25)
    return Assessment(round(min(score, 1.0), 3), fields, issues)


def retry_section(report: Assessment, doc: Document) -> str | None:
    """Only narrow a request if a single reconstruction problem can be isolated."""
    if len(report.issues) == 1:
        key = next(iter(report.issues))
        if key in {"experience", "projects", "education", "skills", "certifications"} and doc.sections[key]:
            return key
    return None


def repair_section(local: CV, fallback: CV, doc: Document, key: str) -> CV:
    """Discard unrelated provider output and keep a repair only if the identified failure clears."""
    if key in {"projects", "experience"}:
        project = key == "projects"
        replacement = [e for e in fallback.experience if (e.type == "project") == project]
        retained = [e for e in local.experience if (e.type == "project") != project]
        if not replacement or len(retained) + len(replacement) > 50:
            return local
        changes = {"experience": retained + replacement if project else replacement + retained}
    else:
        values = getattr(fallback, key)
        if not values:
            return local
        changes = {key: values}
    candidate = local.model_copy(update=changes)
    return local if key in assess(candidate, doc).issues else candidate
