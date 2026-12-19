"""Local EN/BN parsing with a contextual project classifier and optional dual-head encoder."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from . import project_roles
from .encoding import file_sha256
from .normalization import DIGITS, degree_level, known_skills, location_details, normalize, skill, split_skills
from .schemas import CV, Education, Experience

LINE_LABELS: tuple[str, ...] = (
    "OTHER",
    "HEADER_NAME",
    "CONTACT",
    "SUMMARY",
    "SECTION_HEADER",
    "EXP_HEADER",
    "EXP_BODY",
    "PROJECT_HEADER",
    "EDU_ENTRY",
    "SKILL_LINE",
    "CERT_LINE",
    "LANG_LINE",
    "REF_LINE",
)

NER_LABELS: tuple[str, ...] = (
    "O",
    "B-NAME",
    "I-NAME",
    "B-TITLE",
    "I-TITLE",
    "B-COMPANY",
    "I-COMPANY",
    "B-DATE_START",
    "I-DATE_START",
    "B-DATE_END",
    "I-DATE_END",
    "B-DEGREE",
    "I-DEGREE",
    "B-INSTITUTION",
    "I-INSTITUTION",
    "B-YEAR",
    "I-YEAR",
    "B-LOCATION",
    "I-LOCATION",
    "B-SKILL",
    "I-SKILL",
)

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?880[\s\-]?1[3-9]\d{8}|(?<!\d)01[3-9]\d{2}[\s\-]?\d{6}(?!\d)|\+\d{1,3}[\s\-]?\d{6,12})")
INJECTION_RE = re.compile(
    r"(?:ignore (?:all )?(?:previous|prior) instructions|system prompt|disregard (?:above|prior)|"
    r"add .+ to the (?:skills|education|experience) array)",
    re.IGNORECASE,
)
METADATA_LINE_RE = re.compile(
    r"^(?:last\s+updated|updated\s+(?:in|on)|curriculum\s+vitae|resume|cv(?:\s+of)?|page\s*\d+)\b",
    re.IGNORECASE,
)
PAGE_FOOTER_RE = re.compile(r"(?:[–—-]\s*\d+\s*/\s*\d+|\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?)\s*$", re.IGNORECASE)
BULLET_PREFIX_RE = project_roles.BULLET
SKILL_CATEGORY_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 &/+.\-]{1,30}:\s*")
INSTITUTION_HINT_RE = re.compile(
    r"\b(?:university|college|institute|school|academy|polytechnic|buet|cuet|ruet|kuet|butex|aiub|nsu|brac|iut|ewu|diu|aust|ulab|sust)\b"
    r"|বিশ্ববিদ্যালয়|কলেজ|ইনস্টিটিউট|স্কুল",
    re.IGNORECASE,
)
EDU_DETAIL_BULLET_RE = re.compile(
    r"^(?:c?gpa|grade|result|relevant\s+coursework|coursework|courses|honors?|awards?|thesis|major|minor|concentration)\b",
    re.IGNORECASE,
)
PROJECT_META_RE = project_roles.LINK
PROSE_VERB_START_RE = re.compile(
    r"^(?:built|implemented|integrated|prevented|developed|designed|created|managed|handled|led|"
    r"delivered|worked|responsible|maintained|optimized|reduced|increased|achieved|added|used|using)\b",
    re.IGNORECASE,
)
NON_SKILL_LABELS = {
    "languages",
    "programming languages",
    "frontend",
    "backend",
    "databases",
    "databases and orm",
    "tools",
    "tools and testing",
    "frameworks",
    "libraries",
    "repositories",
    "repository",
    "relevant coursework",
    "coursework",
    "cgpa",
    "gpa",
}

SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "summary": (
        "summary",
        "professional summary",
        "career objective",
        "objective",
        "profile",
        "about me",
        "সারসংক্ষেপ",
        "উদ্দেশ্য",
    ),
    "skills": (
        "skills",
        "technical skills",
        "skills summary",
        "core skills",
        "key skills",
        "core competencies",
        "competencies",
        "technologies",
        "দক্ষতা",
        "কারিগরি দক্ষতা",
    ),
    "experience": (
        "experience",
        "work experience",
        "employment",
        "employment history",
        "work history",
        "career history",
        "professional experience",
        "অভিজ্ঞতা",
        "কাজের অভিজ্ঞতা",
        "কর্মঅভিজ্ঞতা",
    ),
    "projects": ("projects", "key projects", "personal projects", "academic projects", "প্রকল্প"),
    "education": (
        "education",
        "educational qualification",
        "educational qualifications",
        "academic background",
        "educational background",
        "academic qualification",
        "শিক্ষাগত যোগ্যতা",
        "শিক্ষা",
    ),
    "certifications": ("certifications", "certificates", "training", "licenses", "প্রশিক্ষণ", "সার্টিফিকেশন"),
    "languages": ("languages", "language", "language skills", "language proficiency", "ভাষা", "ভাষাগত দক্ষতা"),
    "other": ("research", "publications", "awards", "interests", "extracurricular activities"),
    "references": ("references", "referees", "রেফারেন্স"),
}

INLINE_FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("name", "full name", "নাম", "নামের বিবরণ"),
    "location": ("location", "address", "present address", "city", "অবস্থান", "ঠিকানা"),
    "email": ("email", "e-mail", "ইমেইল"),
    "phone": ("phone", "mobile", "contact", "cell", "ফোন", "মোবাইল"),
}

DATE_TOKEN = (
    r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{4}|"
    r"(?:19|20)\d{2}-\d{2}|(?:19|20)\d{2})"
)
END_DATE_TOKEN = rf"(?:{DATE_TOKEN}|present|current|ongoing|now|বর্তমান|চলমান)"
DATE_RANGE_RE = re.compile(
    rf"({DATE_TOKEN})\s*(?:-|–|—|to|till|থেকে)\s*({END_DATE_TOKEN})",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
KNOWN_LANGUAGES = {
    "english": "English",
    "bengali": "Bengali",
    "bangla": "Bangla",
    "বাংলা": "Bangla",
    "ইংরেজি": "English",
    "hindi": "Hindi",
    "urdu": "Urdu",
    "arabic": "Arabic",
    "german": "German",
    "french": "French",
    "japanese": "Japanese",
}


def _to_ascii_digits(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(DIGITS)


def _normalize_date_str(raw: str) -> str:
    cleaned = _to_ascii_digits(raw).strip()
    low = cleaned.casefold()
    if low in {"present", "current", "ongoing", "now"}:
        return "Present"
    if low in {"বর্তমান", "চলমান"}:
        return cleaned
    for fmt in ("%Y-%m", "%b %Y", "%B %Y"):
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m")
        except ValueError:
            pass
    return cleaned[:200]


def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    if METADATA_LINE_RE.search(stripped) or PAGE_FOOTER_RE.search(stripped):
        return True
    return False


def _match_header_line(line: str, active_section: str | None = None) -> tuple[str | None, str]:
    """Detect standalone or inline section header ('Skills: Python, SQL' -> ('skills', 'Python, SQL'))."""
    raw = line.strip()
    if BULLET_PREFIX_RE.match(raw):
        return None, ""
    stripped = raw.strip()
    if not stripped:
        return None, ""
    if ":" in stripped:
        head, rest = stripped.split(":", 1)
        head_norm = normalize(head)
        rest_stripped = rest.strip()
        # Inside Technical Skills, 'Languages: TypeScript, Python, Go' is a skill category, not spoken Languages.
        if active_section == "skills" and head_norm in SECTION_KEYWORDS["languages"]:
            rest_norm = normalize(rest_stripped)
            has_spoken = any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", rest_norm) for k in KNOWN_LANGUAGES)
            if not has_spoken or known_skills(rest_stripped):
                return None, ""
        for sec, variants in SECTION_KEYWORDS.items():
            if head_norm in variants:
                return sec, rest_stripped
        for fld, variants in INLINE_FIELD_KEYWORDS.items():
            if head_norm in variants:
                return f"field:{fld}", rest_stripped
    norm = normalize(stripped.rstrip(":"))
    if len(stripped) <= 45:
        for sec, variants in SECTION_KEYWORDS.items():
            if norm in variants:
                return sec, ""
    return None, ""


def _infer_exp_type(title: str, section: str) -> str:
    if section == "projects":
        return "project"
    low = title.casefold()
    if any(word in low for word in ("intern", "internship", "trainee", "শিক্ষানবিশ")):
        return "internship"
    if any(word in low for word in ("freelance", "consultant", "self-employed")):
        return "freelance"
    return "job"


def _split_title_company(header_text: str) -> tuple[str, str]:
    clean = re.sub(r"\([^)]*\)", "", header_text).strip(" -–—|,:")
    if " at " in clean.lower():
        idx = clean.lower().index(" at ")
        return clean[:idx].strip(" -–—|,"), clean[idx + 4 :].strip(" -–—|,")
    for sep in (" | ", " — ", " – ", " - ", ", "):
        if sep in clean:
            left, right = clean.split(sep, 1)
            if left.strip() and right.strip():
                return left.strip()[:200], right.strip()[:200]
    return clean[:200], ""


def _looks_like_tech_list(line: str) -> bool:
    if "," not in line or line.endswith((".", "।", "!", "?")) or re.search(r",\s*(and|or|এবং)\s", line, re.I):
        return False
    if any(sep in line for sep in (" - ", " – ", " — ", " | ")) or PROSE_VERB_START_RE.search(line):
        return False
    tokens = [t.strip() for t in line.split(",") if t.strip()]
    if len(tokens) < 2:
        return False
    avg_words = sum(len(t.split()) for t in tokens) / len(tokens)
    return avg_words <= 3.0


def _parse_projects(lines: list[str]) -> list[Experience]:
    lines = [s for s in lines if not INJECTION_RE.search(s) and not _is_noise_line(s)]
    predictions = project_roles.predict_roles(lines)
    entries = []
    current = None
    stack = ""

    def finish():
        if current:
            current["explicit_tech"] = [s.strip() for s in re.split(r"[,;|•]", stack) if 0 < len(s.strip()) <= 60]
            entries.append(_finalize_experience(current, "projects"))

    in_stack = False
    for index, (raw, (role, confidence)) in enumerate(zip(lines, predictions, strict=True)):
        line = BULLET_PREFIX_RE.sub("", raw).strip()
        if not line or line in {"•", "▪", "◦", "−"} or PROJECT_META_RE.match(line):
            in_stack = False
            continue
        prefix = project_roles.STACK.match(line)
        if prefix:
            stack = (stack + ", " if stack else "") + line[prefix.end() :]
            in_stack = True
            continue
        bullet = bool(BULLET_PREFIX_RE.match(raw))
        heading, colon, inline = line.partition(": ")
        structured = bool(project_roles.SEPARATOR.search(heading)) and not heading.endswith((".", "।"))
        if bullet and colon and index + 1 < len(lines):
            # Inline titles can include the entire first sentence, including its punctuation.
            structured |= bool(project_roles.STACK.match(BULLET_PREFIX_RE.sub("", lines[index + 1])))
        if current and not bullet and not structured:
            if in_stack and (stack.endswith(",") or (role == "continuation" and confidence > 0.6)):
                stack += " " + line
                continue
            if (
                not current["desc_parts"]
                and not stack
                and _looks_like_tech_list(line)
                and ((role == "stack" and confidence >= 0.7) or len(known_skills(line)) >= 2)
            ):
                stack = line
                in_stack = True
                continue
        in_stack = False
        # Never promote a clipped sentence to a title just because it is short.
        title = role == "title" and confidence >= 0.65 and not line.endswith((".", "।", ",", ";"))
        if bullet and not colon and confidence <= 0.9:
            title = False
        if current and (PROSE_VERB_START_RE.match(line) or not (structured or title)):
            current["desc_parts"].append(line)
            continue
        finish()
        if len(entries) >= 50:
            return entries
        stack = ""
        match = DATE_RANGE_RE.search(_to_ascii_digits(heading))
        if match:
            heading = heading[: match.start()] + heading[match.end() :]
        current = {
            "title": heading.strip(" -–—|,:")[:200],
            "company": "",
            "start_date": _normalize_date_str(match[1]) if match else "",
            "end_date": _normalize_date_str(match[2]) if match else "",
            "desc_parts": [inline] if colon and inline else [],
        }
    finish()
    return entries


def _parse_experience_lines(lines: list[str], section: str) -> list[Experience]:
    if section == "projects":
        return _parse_projects(lines)
    entries: list[Experience] = []
    current: dict | None = None

    for raw_line in lines:
        raw_stripped = raw_line.strip()
        is_bullet = bool(BULLET_PREFIX_RE.match(raw_stripped))
        line = BULLET_PREFIX_RE.sub("", raw_stripped).strip() if is_bullet else raw_stripped
        if not line or INJECTION_RE.search(line) or _is_noise_line(line):
            continue
        ascii_line = _to_ascii_digits(line)
        date_match = DATE_RANGE_RE.search(ascii_line) if not is_bullet else None

        if date_match or current is None:
            if current is not None:
                entries.append(_finalize_experience(current, section))
            start_date = _normalize_date_str(date_match.group(1)) if date_match else ""
            end_date = _normalize_date_str(date_match.group(2)) if date_match else ""
            without_dates = (
                (ascii_line[: date_match.start()] + " " + ascii_line[date_match.end() :]).strip()
                if date_match
                else line
            )
            if date_match and ascii_line[: date_match.start()].strip(" (|–—-"):
                before, after = ascii_line[: date_match.start()], ascii_line[date_match.end() :].strip(" )|–—-")
                if after.lower() in {"remote", "hybrid", "onsite"} or after.isdigit() or any(location_details(after)):
                    without_dates = before.rstrip(" (")
            title, company = _split_title_company(without_dates)
            current = {
                "title": title,
                "company": company,
                "start_date": start_date,
                "end_date": end_date,
                "desc_parts": [],
                "explicit_tech": [],
            }
        elif not PROJECT_META_RE.search(line):
            current["desc_parts"].append(line)

    if current is not None:
        entries.append(_finalize_experience(current, section))
    return entries[:50]


def _finalize_experience(item: dict, section: str) -> Experience:
    description = " ".join(item["desc_parts"]).strip()[:2000]
    tech_list: list[str] = []
    seen_tech: set[str] = set()
    for raw_t in item.get("explicit_tech", []):
        key = skill(raw_t) or raw_t.casefold()
        if key and key not in seen_tech:
            seen_tech.add(key)
            tech_list.append(raw_t[:200])
    for detected in sorted(known_skills(f"{item['title']} {description}")):
        if detected not in seen_tech:
            seen_tech.add(detected)
            tech_list.append(detected)
    return Experience(
        type=_infer_exp_type(item["title"], section),
        title=item["title"][:200],
        company=item["company"][:200],
        start_date=item["start_date"][:200],
        end_date=item["end_date"][:200],
        description=description,
        tech=tech_list[:100],
    )


def _clean_institution_line(ascii_line: str) -> tuple[str, str]:
    date_match = DATE_RANGE_RE.search(ascii_line)
    year_str = ""
    text = ascii_line
    if date_match:
        s_d = _normalize_date_str(date_match.group(1))
        e_d = _normalize_date_str(date_match.group(2))
        year_str = f"{s_d[:4]} - {e_d[:4] if e_d[:4].isdigit() else e_d}" if s_d else e_d
        text = (ascii_line[: date_match.start()] + " " + ascii_line[date_match.end() :]).strip()
    else:
        years = YEAR_RE.findall(ascii_line)
        if years:
            year_str = years[-1]
            text = re.sub(r"\(?\b(?:19|20)\d{2}\b\)?", "", text)
    # Strip trailing location after en-dash / em-dash / pipe (e.g., "AIUB – Dhaka, Bangladesh").
    parts = [p.strip(" ,-|—–") for p in re.split(r"\s*[–—|]\s*", text) if p.strip(" ,-|—–")]
    kept = [p for p in parts if not (any(location_details(p)) and not INSTITUTION_HINT_RE.search(p))]
    inst = " - ".join(kept) if kept else text.strip(" ,-|—–")
    city = re.search(r"[, ]+([\w-]+),\s*Bangladesh$", inst, re.I)
    if city and any(location_details(city[1])):
        inst = inst[: city.start()].rstrip(", ")
    return inst[:200], year_str[:200]


def _parse_education_lines(lines: list[str]) -> list[Education]:
    entries: list[Education] = []
    pending_inst: tuple[str, str] | None = None

    for raw_line in lines:
        raw_stripped = raw_line.strip()
        is_bullet = bool(BULLET_PREFIX_RE.match(raw_stripped))
        line = BULLET_PREFIX_RE.sub("", raw_stripped).strip() if is_bullet else raw_stripped
        if not line or INJECTION_RE.search(line) or _is_noise_line(line):
            continue
        if entries and line.lower().startswith("duration:"):
            _, duration = _clean_institution_line(_to_ascii_digits(line))
            if duration:
                entries[-1].year = duration
            continue
        if EDU_DETAIL_BULLET_RE.search(line):
            continue
        ascii_line = _to_ascii_digits(line)
        has_degree = degree_level(line) is not None or bool(re.match(r"higher school certificate", line, re.I))
        has_inst = bool(INSTITUTION_HINT_RE.search(line))
        if is_bullet and not (has_inst or has_degree):
            continue
        if entries and entries[-1].degree.lower().endswith((" and", " &")) and not has_degree:
            entries[-1].degree = (entries[-1].degree + " " + line)[:200]
            continue
        if has_inst and not has_degree and entries and not INSTITUTION_HINT_RE.search(entries[-1].institution):
            if re.match(r"^(university|college|institute)\b", line, re.I) and not pending_inst:
                tail, year = _clean_institution_line(ascii_line)
                entries[-1].institution = (entries[-1].institution + " " + tail).strip()[:200]
                entries[-1].year = year or entries[-1].year
                continue

        # A school name may have no institution keyword, e.g. an uppercase brand followed by a city.
        if not has_degree and re.match(r"^[A-Z][A-Z ]+ [\w-]+, Bangladesh$", line):
            has_inst = True

        if has_inst and not has_degree:
            if pending_inst is not None:
                entries.append(Education(degree="", institution=pending_inst[0], year=pending_inst[1]))
            pending_inst = _clean_institution_line(ascii_line)
            continue

        if has_degree:
            dates = DATE_RANGE_RE.search(ascii_line)
            if (
                dates
                and INSTITUTION_HINT_RE.search(ascii_line[: dates.start()])
                and degree_level(ascii_line[dates.end() :])
            ):
                pending_inst = _clean_institution_line(ascii_line[: dates.end()])
                ascii_line = ascii_line[dates.end() :].strip()
            _, year = _clean_institution_line(ascii_line)
            cleaned = DATE_RANGE_RE.sub("", ascii_line)
            cleaned = re.sub(r"\(?\b(?:19|20)\d{2}\b\)?", "", cleaned).strip(" ,-|—–")
            cleaned = re.split(r";\s*c?gpa\b", cleaned, flags=re.I)[0]
            if pending_inst is not None:
                inst_name, inst_year = pending_inst
                pending_inst = None
                entries.append(Education(degree=cleaned[:200], institution=inst_name, year=year or inst_year))
            else:
                parts = [p.strip() for p in re.split(r"[,|—–]|\s+-\s+", cleaned, maxsplit=1) if p.strip()]
                degree = parts[0][:200] if parts else cleaned[:200]
                institution = _clean_institution_line(parts[1])[0] if len(parts) > 1 else ""
                entries.append(Education(degree=degree, institution=institution, year=year))
            continue

        if entries and not entries[-1].institution:
            inst_name, inst_year = _clean_institution_line(ascii_line)
            entries[-1].institution = inst_name
            if not entries[-1].year and inst_year:
                entries[-1].year = inst_year

    if pending_inst is not None:
        entries.append(Education(degree="", institution=pending_inst[0], year=pending_inst[1]))
    return entries[:20]


def estimate_confidence(cv: CV, raw_lines: list[str]) -> float:
    """Compute a transparent 0.0-1.0 confidence score for local CV extraction quality."""
    score = 0.0
    if cv.skills:
        score += 0.30 if len(cv.skills) >= 2 else 0.18
    if cv.experience:
        score += 0.25
        if any(e.start_date for e in cv.experience):
            score += 0.10
    if cv.education and any(degree_level(e.degree) is not None for e in cv.education):
        score += 0.20
    elif cv.education:
        score += 0.10
    if cv.name:
        score += 0.08
    if cv.location or cv.email or cv.phone:
        score += 0.07
    if len(raw_lines) >= 12 and not cv.experience and not cv.education and len(cv.skills) < 2:
        score *= 0.5
    return round(min(score, 1.0), 3)


class RuleBasedCVParser:
    """Section-based EN/BN parser with contextual project reconstruction."""

    def parse_with_confidence(self, text: str) -> tuple[CV, float]:
        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        sections: dict[str, list[str]] = {k: [] for k in SECTION_KEYWORDS}
        header_lines: list[str] = []
        inline_fields: dict[str, str] = {}
        active_section: str | None = None

        for line in raw_lines:
            if INJECTION_RE.search(line) or _is_noise_line(line):
                continue
            tag, remainder = _match_header_line(line, active_section=active_section)
            if tag and tag.startswith("field:"):
                field_name = tag.split(":", 1)[1]
                if remainder and field_name not in inline_fields:
                    inline_fields[field_name] = remainder
                continue
            if tag is not None:
                active_section = tag
                if remainder:
                    sections[active_section].append(remainder)
                continue
            if active_section is None:
                header_lines.append(line)
            else:
                sections[active_section].append(line)

        safe_text = "\n".join(ln for ln in raw_lines if not INJECTION_RE.search(ln) and not _is_noise_line(ln))
        email_match = EMAIL_RE.search(inline_fields.get("email", "") or safe_text)
        email = email_match.group(0)[:200] if email_match else ""
        phones = list(
            dict.fromkeys(PHONE_RE.findall(_to_ascii_digits(inline_fields.get("phone", "") + " " + safe_text)))
        )[:10]

        # Candidate name from inline field or first clean header line.
        name = inline_fields.get("name", "").strip()[:200]
        if not name:
            for candidate in header_lines[:5]:
                if EMAIL_RE.search(candidate) or PHONE_RE.search(_to_ascii_digits(candidate)):
                    continue
                if (
                    "github.com" in candidate.lower()
                    or "linkedin.com" in candidate.lower()
                    or "http" in candidate.lower()
                ):
                    continue
                if any(location_details(candidate)) and len(candidate.split()) <= 3:
                    continue
                head_clean = re.split(r"\s[-|—–]\s", candidate)[0].strip()
                if 2 <= len(head_clean) <= 80:
                    name = head_clean[:200]
                    break

        # Location from explicit field or header lines.
        location = inline_fields.get("location", "").strip()[:200]
        if not location:
            for candidate in header_lines[:6]:
                districts, divisions, _ = location_details(candidate)
                if districts or divisions:
                    parts = [p.strip() for p in re.split(r"[|•]", candidate) if any(location_details(p))]
                    location = (parts[0] if parts else candidate)[:200]
                    break

        # Summary.
        summary = " ".join(sections["summary"]).strip()[:2000]

        # Skills: explicit Skills section (stripping category prefixes like 'Languages:', 'Frontend:')
        # + known skills from Experience/Projects.
        raw_skills: list[str] = []
        for s_line in sections["skills"]:
            s_clean = SKILL_CATEGORY_PREFIX_RE.sub("", BULLET_PREFIX_RE.sub("", s_line.strip()))
            s_clean = re.sub(r"\(([^()]*,[^()]*)\)", r", \1", s_clean)
            for item in re.split(r"[,;|\n•]", s_clean):
                cleaned = item.strip(" -*▪◦").rstrip(".")
                if cleaned and len(cleaned) <= 60 and cleaned.casefold() not in NON_SKILL_LABELS:
                    raw_skills.append(cleaned)
        exp_entries = _parse_experience_lines(sections["experience"], "experience") + _parse_experience_lines(
            sections["projects"], "projects"
        )
        seen_canonical = {skill(s) or s.casefold() for s in raw_skills if s}
        for entry in exp_entries:
            for tech_item in entry.tech:
                key = skill(tech_item) or tech_item.casefold()
                if key and key not in seen_canonical:
                    raw_skills.append(tech_item)
                    seen_canonical.add(key)
        if not raw_skills and not sections["skills"]:
            for detected in sorted(known_skills(safe_text)):
                raw_skills.append(detected)

        # Deduplicate while preserving original display casing.
        dedup_skills: list[str] = []
        emitted: set[str] = set()
        for item in raw_skills:
            key = skill(item) or item.casefold()
            if key and key not in emitted:
                emitted.add(key)
                dedup_skills.append(item[:200])

        edu_entries = _parse_education_lines(sections["education"])

        languages: list[str] = []
        for l_line in sections["languages"]:
            norm_l = normalize(l_line)
            matched_in_line = False
            for key, label in KNOWN_LANGUAGES.items():
                if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", norm_l) and label not in languages:
                    languages.append(label)
                    matched_in_line = True
            if not matched_in_line:
                for tok in split_skills(l_line):
                    if tok in KNOWN_LANGUAGES and KNOWN_LANGUAGES[tok] not in languages:
                        languages.append(KNOWN_LANGUAGES[tok])
        if not languages:
            norm_all = normalize(safe_text)
            for key, label in KNOWN_LANGUAGES.items():
                if re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", norm_all) and label not in languages:
                    languages.append(label)

        certifications = [c.lstrip("•-*▪◦ ").strip()[:200] for c in sections["certifications"] if c.strip()][:30]
        references = [r.lstrip("•-*▪◦ ").strip()[:200] for r in sections["references"] if r.strip()][:20]

        cv = CV(
            name=name,
            email=email,
            phone=phones,
            location=location,
            summary=summary,
            skills=dedup_skills[:100],
            experience=exp_entries[:50],
            education=edu_entries[:20],
            languages=list(dict.fromkeys(languages))[:20],
            certifications=certifications,
            references=references,
        )
        return cv, estimate_confidence(cv, raw_lines)


def decode_bio_spans(
    text: str, offsets: list[tuple[int, int]], tag_ids: list[int], labels: tuple[str, ...]
) -> dict[str, list[str]]:
    """Decode verbatim character spans from BIO token predictions (zero hallucination)."""
    spans: dict[str, list[str]] = {}
    active_type: str | None = None
    span_start: int | None = None
    span_end: int | None = None

    def flush() -> None:
        nonlocal active_type, span_start, span_end
        if active_type and span_start is not None and span_end is not None and span_end > span_start:
            s_idx, e_idx = span_start, span_end
            # Snap partial subword boundaries to whole word boundaries so SentencePiece
            # splits (e.g. "Fast" + "API") never emit truncated fragments.
            while s_idx > 0 and text[s_idx - 1].isalnum() and text[s_idx].isalnum():
                s_idx -= 1
            while e_idx < len(text) and text[e_idx - 1].isalnum() and text[e_idx].isalnum():
                e_idx += 1
            fragment = text[s_idx:e_idx].strip(" ,-|—–:;()•")
            if fragment:
                spans.setdefault(active_type, []).append(fragment)
        active_type = None
        span_start = None
        span_end = None

    for (start, end), tid in zip(offsets, tag_ids, strict=False):
        if start == end:
            continue
        tag = labels[tid] if 0 <= tid < len(labels) else "O"
        if tag.startswith("B-"):
            flush()
            active_type = tag[2:]
            span_start, span_end = start, end
        elif tag.startswith("I-") and active_type == tag[2:] and span_start is not None:
            span_end = end
        else:
            flush()
    flush()
    return spans


class ONNXCVParser:
    """Shared-backbone dual-head INT8 ONNX CV parser (Line Classifier + BIO Span NER)."""

    def __init__(self, directory: Path, threads: int = 2):
        bundle_path = directory / "parser_bundle.json"
        if not bundle_path.is_file():
            raise FileNotFoundError("parser_bundle.json not found")
        manifest = json.loads(bundle_path.read_text(encoding="utf-8"))
        for relative, expected in manifest["files"].items():
            path = directory / relative
            if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
                raise ValueError("Invalid parser bundle path")
            if file_sha256(path) != expected:
                raise ValueError("Parser bundle checksum mismatch")
        self.line_labels = tuple(manifest.get("line_labels", LINE_LABELS))
        self.ner_labels = tuple(manifest.get("ner_labels", NER_LABELS))
        self.max_length = int(manifest.get("max_length", 96))
        model_file = manifest["model_file"]
        if model_file not in manifest["files"]:
            raise ValueError("Parser ONNX model must be covered by bundle checksum")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(directory / model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.outputs = [item.name for item in self.session.get_outputs()]
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(length=self.max_length)
        self.rules = RuleBasedCVParser()

    def predict_lines(self, lines: list[str]) -> list[tuple[str, dict[str, list[str]]]]:
        results: list[tuple[str, dict[str, list[str]]]] = []
        for start in range(0, len(lines), 16):
            batch = lines[start : start + 16]
            encodings = self.tokenizer.encode_batch(batch)
            values = {
                "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in encodings], dtype=np.int64),
            }
            feeds = {name: values[name] for name in self.inputs if name in values}
            raw_outputs = self.session.run(None, feeds)
            line_logits = np.asarray(raw_outputs[0])
            token_logits = np.asarray(raw_outputs[1])
            line_preds = np.argmax(line_logits, axis=-1).tolist()
            token_preds = np.argmax(token_logits, axis=-1).tolist()
            for line_text, enc, l_idx, t_ids in zip(batch, encodings, line_preds, token_preds, strict=True):
                role = self.line_labels[l_idx] if 0 <= l_idx < len(self.line_labels) else "OTHER"
                spans = decode_bio_spans(line_text, enc.offsets, t_ids, self.ner_labels)
                results.append((role, spans))
        return results

    def parse_with_confidence(self, text: str) -> tuple[CV, float]:
        base_cv, base_conf = self.rules.parse_with_confidence(text)
        raw_lines = [
            ln.strip()
            for ln in text.splitlines()
            if ln.strip() and not INJECTION_RE.search(ln) and not _is_noise_line(ln)
        ][:160]
        if not raw_lines:
            return base_cv, base_conf

        predictions = self.predict_lines(raw_lines)
        name = base_cv.name
        location = base_cv.location
        summary_parts: list[str] = []
        non_skill_lines = {
            line_text.casefold()
            for line_text, (role, _) in zip(raw_lines, predictions, strict=True)
            if role in {"EXP_HEADER", "PROJECT_HEADER", "EDU_ENTRY", "HEADER_NAME", "CONTACT", "SECTION_HEADER"}
            and not BULLET_PREFIX_RE.match(line_text)
        }
        extra_skills: list[str] = []
        emitted_skills: set[str] = set()

        def _add_skill(candidate: str) -> None:
            cleaned = SKILL_CATEGORY_PREFIX_RE.sub("", candidate).strip(" -*▪◦,;:|•").rstrip(".")
            if not cleaned or len(cleaned) > 60:
                return
            low = cleaned.casefold()
            if low in NON_SKILL_LABELS or PROSE_VERB_START_RE.search(cleaned) or PROJECT_META_RE.search(cleaned):
                return
            if EDU_DETAIL_BULLET_RE.search(cleaned):
                return
            if len(cleaned.split()) > 4 and not known_skills(cleaned):
                return
            # Filter out rule-based leaks when the neural model knows the whole line is experience/education.
            if (
                not base_cv.experience
                and any(
                    low == nsl or re.search(r"(?<!\w)" + re.escape(low) + r"(?!\w)", nsl) for nsl in non_skill_lines
                )
                and not known_skills(cleaned)
            ):
                return
            key = skill(cleaned) or low
            if key and key not in emitted_skills:
                emitted_skills.add(key)
                extra_skills.append(cleaned[:200])

        for s in base_cv.skills:
            _add_skill(s)

        neural_exp: list[Experience] = []
        neural_edu: list[Education] = []

        active_section = None
        seen_sections = set()
        for line_text, (role, spans) in zip(raw_lines, predictions, strict=True):
            tag, remainder = _match_header_line(line_text, active_section)
            if tag:
                if tag.startswith("field:"):
                    continue
                active_section = tag
                seen_sections.add(tag)
                # Do not attach bullets from a later section to an unheaded job.
                if not remainder:
                    continue
            # The contextual decoder owns explicit project blocks, including their skills.
            if active_section in {"projects", "other", "languages", "references"}:
                continue
            is_bullet = bool(BULLET_PREFIX_RE.match(line_text))
            clean_line = BULLET_PREFIX_RE.sub("", line_text).strip() if is_bullet else line_text
            if not name and not is_bullet and (spans.get("NAME") or role == "HEADER_NAME"):
                name = (spans["NAME"][0] if spans.get("NAME") else clean_line)[:200]
            if not location and spans.get("LOCATION"):
                location = spans["LOCATION"][0][:200]
            if role == "SUMMARY" and active_section in {None, "summary"}:
                summary_parts.append(clean_line)
            if role in {"SKILL_LINE", "EXP_BODY", "SUMMARY"} and active_section in {None, "experience", "summary"}:
                for s in spans.get("SKILL", []):
                    for canonical in sorted(known_skills(s)):
                        _add_skill(canonical)
            if (
                role in {"EXP_HEADER", "PROJECT_HEADER"}
                and active_section is None
                and not is_bullet
                and not EDU_DETAIL_BULLET_RE.search(clean_line)
                and not PROJECT_META_RE.search(clean_line)
                and not PROSE_VERB_START_RE.search(clean_line)
            ):
                title = (spans.get("TITLE") or [""])[0]
                company = (spans.get("COMPANY") or [""])[0]
                start_d = _normalize_date_str((spans.get("DATE_START") or [""])[0]) if spans.get("DATE_START") else ""
                end_d = _normalize_date_str((spans.get("DATE_END") or [""])[0]) if spans.get("DATE_END") else ""
                if not title:
                    title, fallback_co = _split_title_company(clean_line)
                    company = company or fallback_co
                neural_exp.append(
                    Experience(
                        type=_infer_exp_type(title, "projects" if role == "PROJECT_HEADER" else "experience"),
                        title=title[:200],
                        company=company[:200],
                        start_date=start_d[:200],
                        end_date=end_d[:200],
                        description="",
                        tech=sorted(known_skills(clean_line))[:100],
                    )
                )
            elif (
                active_section is None
                and (role == "EXP_BODY" or is_bullet)
                and neural_exp
                and not PROJECT_META_RE.search(clean_line)
            ):
                prev = neural_exp[-1]
                prev.description = (prev.description + " " + clean_line).strip()[:2000]
                prev.tech = sorted(set(prev.tech) | known_skills(clean_line))[:100]
            elif (
                role == "EDU_ENTRY"
                and active_section in {None, "education"}
                and not is_bullet
                and not EDU_DETAIL_BULLET_RE.search(clean_line)
            ):
                deg = (spans.get("DEGREE") or [clean_line])[0][:200]
                inst = (spans.get("INSTITUTION") or [""])[0][:200]
                yr = _to_ascii_digits((spans.get("YEAR") or [""])[0])[:200]
                neural_edu.append(Education(degree=deg, institution=inst, year=yr))

        # Recover unheaded entries by type without replacing explicit sections or duplicating jobs.
        merged_exp = list(base_cv.experience)
        for project, section in ((False, "experience"), (True, "projects")):
            if section not in seen_sections and not any((e.type == "project") == project for e in merged_exp):
                merged_exp.extend(e for e in neural_exp if (e.type == "project") == project)
        merged_cv = CV(
            name=name,
            email=base_cv.email,
            phone=base_cv.phone,
            location=location,
            summary=(base_cv.summary or " ".join(summary_parts))[:2000],
            skills=list(dict.fromkeys(extra_skills))[:100],
            experience=merged_exp[:50],
            education=(base_cv.education or neural_edu)[:20],
            languages=base_cv.languages,
            certifications=base_cv.certifications,
            references=base_cv.references,
        )
        conf = max(base_conf, estimate_confidence(merged_cv, raw_lines))
        return merged_cv, conf


class LocalCVParserEngine:
    """Facade selecting ONNXCVParser when parser_bundle.json is available, else RuleBasedCVParser."""

    def __init__(self, model_dir: Path | None = None, threads: int = 2):
        self.onnx: ONNXCVParser | None = None
        self.rules = RuleBasedCVParser()
        if model_dir and (model_dir / "parser_bundle.json").is_file():
            self.onnx = ONNXCVParser(model_dir, threads=threads)

    @property
    def mode(self) -> str:
        return "local-onnx" if self.onnx is not None else "local-rules"

    def parse_with_confidence(self, text: str) -> tuple[CV, float]:
        if self.onnx is not None:
            return self.onnx.parse_with_confidence(text)
        return self.rules.parse_with_confidence(text)
