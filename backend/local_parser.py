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
from .normalization import DIGITS, degree_level, known_skills, location_details, skill
from .parsing.confidence import Assessment, assess
from .parsing.contacts import extract_contacts
from .parsing.sections import Document, certificates, segment, spoken_languages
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


def parse_sections(text: str) -> Document:
    return segment(
        [
            s
            for line in text.splitlines()
            if (s := line.strip()) and not INJECTION_RE.search(s) and not _is_noise_line(s)
        ]
    )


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


def _employment_metadata(line: str) -> tuple[str, str, str, str] | None:
    """Parse a dated client/collaboration metadata line without implying employment."""
    match = re.match(r"^(industry\s+collaboration|client\s+project)\s*:\s*(.+)$", line, re.I)
    dates = DATE_RANGE_RE.search(_to_ascii_digits(line)) if match else None
    if not match or not dates:
        return None
    relationship = match.group(1).casefold()
    before_date = line[: dates.start()]
    company = re.sub(r"^(?:industry\s+collaboration|client\s+project)\s*:\s*", "", before_date, flags=re.I)
    company = company.split("|", 1)[0].strip(" ,-|–—")
    if re.search(r",\s*Bangladesh$", company, re.I):
        company = re.sub(r",\s*Bangladesh$", "", company, flags=re.I).strip()
    start = _normalize_date_str(dates.group(1))
    end = _normalize_date_str(dates.group(2))
    return relationship, company[:200], start, end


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
    def clean_project_line(value: str) -> str:
        # PDF text extraction may leave font glyph placeholders beside project titles.
        value = re.sub(r"\(cid:\d+\)|\ufffd", " ", value, flags=re.I)
        return re.sub(r"\s+", " ", value).strip().rstrip("§\x80 ").strip()

    metadata = re.compile(r"^(?:authors?|research\s+supervisor|supervisor)\s*:", re.IGNORECASE)
    lines = [
        clean
        for raw in lines
        if not INJECTION_RE.search(raw)
        and not _is_noise_line(raw)
        and not metadata.match(clean := clean_project_line(raw))
    ]
    predictions = project_roles.predict_roles(lines)
    entries = []
    current = None
    stack = ""

    def finish():
        if current:
            current["explicit_tech"] = [
                s.strip().rstrip(".") for s in re.split(r"[,;|•]", stack) if 0 < len(s.strip().rstrip(".")) <= 60
            ]
            entries.append(_finalize_experience(current, "projects"))

    in_stack = False
    for index, (raw, (role, confidence)) in enumerate(zip(lines, predictions, strict=True)):
        line = BULLET_PREFIX_RE.sub("", raw).strip()
        if not line or line in {"•", "▪", "◦", "−"} or PROJECT_META_RE.match(line):
            in_stack = False
            continue
        thesis = re.match(r"^(?:undergraduate\s+)?thesis\s*:\s*(.+)$", line, re.I)
        if thesis:
            line = thesis.group(1)
            line = re.sub(r"\s*\|\s*(?:lead|primary|co-)?\s*(?:technical\s+)?researcher\b.*$", "", line, flags=re.I)
        prefix = project_roles.STACK.match(line)
        if prefix:
            stack = (stack + ", " if stack else "") + line[prefix.end() :]
            in_stack = True
            continue
        bullet = bool(BULLET_PREFIX_RE.match(raw))
        if current and not bullet:
            project_key = current["title"].split(" - ", 1)[0].split(" | ", 1)[0].strip()
            subtitle = re.match(rf"^{re.escape(project_key)}:\s*(.+)$", line, re.I)
            if subtitle and project_key:
                current["desc_parts"].append(subtitle.group(1))
                continue
        heading, colon, inline = line.partition(": ")
        structured = bool(project_roles.SEPARATOR.search(heading)) and not heading.endswith((".", "।"))
        if bullet and colon and index + 1 < len(lines):
            # Inline titles can include the entire first sentence, including its punctuation.
            structured |= bool(project_roles.STACK.match(BULLET_PREFIX_RE.sub("", lines[index + 1])))
        if current and not bullet and not structured:
            if in_stack and (
                stack.endswith(",")
                or (
                    role == "continuation"
                    and confidence > 0.6
                    and (_looks_like_tech_list(line) or len(line.split()) <= 4)
                )
            ):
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
        title = bool(thesis) or (role == "title" and confidence >= 0.65 and not line.endswith((".", "।", ",", ";")))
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

    for line_index, raw_line in enumerate(lines):
        raw_stripped = raw_line.strip()
        is_bullet = bool(BULLET_PREFIX_RE.match(raw_stripped))
        line = BULLET_PREFIX_RE.sub("", raw_stripped).strip() if is_bullet else raw_stripped
        if not line or INJECTION_RE.search(line) or _is_noise_line(line):
            continue
        ascii_line = _to_ascii_digits(line)
        date_match = DATE_RANGE_RE.search(ascii_line) if not is_bullet else None
        tech_match = re.match(r"^(?:technologies|technical skills|tech stack|stack)\s*:\s*(.+)$", line, re.I)
        metadata = _employment_metadata(line)
        if metadata and current is not None:
            relationship, company, start, end = metadata
            current["company"] = company or current["company"]
            current["start_date"], current["end_date"] = start, end
            current["type"] = "freelance"
            current["desc_parts"].insert(0, relationship.title() + ".")
            continue

        # Dates are often placed on a separate line beneath an engagement heading.
        # Attach them to that heading rather than creating an empty dated entry.
        if (
            date_match
            and current is not None
            and not ascii_line[: date_match.start()].strip()
            and not ascii_line[date_match.end() :].strip()
        ):
            current["start_date"] = _normalize_date_str(date_match.group(1))
            current["end_date"] = _normalize_date_str(date_match.group(2))
            continue

        if tech_match and current is not None:
            current["explicit_tech"].extend(
                value.strip() for value in re.split(r"[,;|•]", tech_match.group(1)) if value.strip()
            )
            continue

        next_line = lines[line_index + 1].strip() if line_index + 1 < len(lines) else ""
        next_metadata = _employment_metadata(next_line)
        next_is_date = bool(DATE_RANGE_RE.fullmatch(_to_ascii_digits(next_line.strip(" ()[]{}.,:;|–—-"))))
        if date_match or current is None or next_is_date or next_metadata:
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
            if next_metadata:
                # Preserve the product subtitle; the organization is on the next line.
                title = re.sub(r"\(cid:\d+\)", "", without_dates).rstrip(" §\x80\ufffd")
                company = ""
            else:
                title, company = _split_title_company(without_dates)
            current = {
                "title": title,
                "company": company,
                "start_date": start_date,
                "end_date": end_date,
                "desc_parts": [],
                "explicit_tech": [],
                "type": "freelance" if next_metadata else "",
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
    for value in item.get("explicit_tech", []):
        raw_t = value.rstrip(".")
        key = skill(raw_t) or raw_t.casefold()
        if key and key not in seen_tech:
            seen_tech.add(key)
            tech_list.append(raw_t[:200])
    # An explicit stack is authoritative. Recover known technologies from prose only when absent.
    inferred_skills = set() if tech_list else known_skills(f"{item['title']} {description}")
    for detected in sorted(inferred_skills):
        if detected not in seen_tech:
            seen_tech.add(detected)
            tech_list.append(detected)
    return Experience(
        type=item.get("type") or _infer_exp_type(item["title"], section),
        title=item["title"][:200],
        company=item["company"][:200],
        start_date=item["start_date"][:200],
        end_date=item["end_date"][:200],
        description=description,
        tech=tech_list[:100],
    )


def _clean_institution_line(ascii_line: str) -> tuple[str, str]:
    expected = re.search(r"expected\s+graduation\s*:?\s*(" + DATE_TOKEN + r")", ascii_line, re.I)
    date_match = DATE_RANGE_RE.search(ascii_line)
    year_str = ""
    text = ascii_line
    if expected:
        year_str = expected.group(1).strip()
    elif date_match:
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


def _is_year_or_date_only(line: str) -> bool:
    """Whether a line contains only a year/date range and harmless punctuation."""
    value = _to_ascii_digits(line).strip(" ()[]{}.,:;|–—-")
    return bool(value and (YEAR_RE.fullmatch(value) or DATE_RANGE_RE.fullmatch(value)))


def _parse_education_lines(lines: list[str]) -> list[Education]:
    entries: list[Education] = []
    pending_inst: tuple[str, str] | None = None

    for raw_line in lines:
        raw_stripped = raw_line.strip()
        is_bullet = bool(BULLET_PREFIX_RE.match(raw_stripped))
        line = BULLET_PREFIX_RE.sub("", raw_stripped).strip() if is_bullet else raw_stripped
        if not line or INJECTION_RE.search(line) or _is_noise_line(line):
            continue
        if (
            entries
            and not pending_inst
            and (re.match(r"^(?:duration|c?gpa|expected graduation)\s*:", line, re.I) or _is_year_or_date_only(line))
        ):
            _, year = _clean_institution_line(_to_ascii_digits(line))
            if year:
                entries[-1].year = year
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
                if "|" in cleaned:
                    degree_part, institution_part = cleaned.split("|", 1)
                    degree = degree_part.strip(" ,-|—–")[:200]
                    institution = _clean_institution_line(institution_part)[0]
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
    return assess(cv, parse_sections("\n".join(raw_lines))).overall


class RuleBasedCVParser:
    """Section-based EN/BN parser with contextual project reconstruction."""

    def parse_with_confidence(self, text: str) -> tuple[CV, float]:
        doc = parse_sections(text)
        cv = self.parse_sections(doc)
        return cv, assess(cv, doc).overall

    def parse_sections(self, doc: Document) -> CV:
        sections, header_lines, inline_fields = doc.sections, doc.header, doc.fields
        email, phones = extract_contacts(header_lines, inline_fields)

        # Candidate name from inline field or first clean header line.
        name = inline_fields.get("name", "").strip()[:200]
        if not name:
            for candidate in header_lines[:5]:
                if (
                    EMAIL_RE.search(candidate)
                    or PHONE_RE.search(_to_ascii_digits(candidate))
                    or extract_contacts([candidate], {})[1]
                ):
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
            source = BULLET_PREFIX_RE.sub("", s_line.strip())
            if EMAIL_RE.search(source) or PROJECT_META_RE.match(source) or PROSE_VERB_START_RE.match(source):
                continue
            s_clean = SKILL_CATEGORY_PREFIX_RE.sub("", source)
            if len(s_clean.split()) > 8 and not re.search(r"[,;|]", s_clean):
                raw_skills.extend(sorted(known_skills(s_clean)))
                continue
            s_clean = re.sub(r"\(([^()]*,[^()]*)\)", r", \1", s_clean)
            for item in re.split(r"[,;|\n•]", s_clean):
                cleaned = item.strip(" -*▪◦").rstrip(".")
                if (
                    cleaned
                    and len(cleaned) <= 60
                    and cleaned.casefold() not in NON_SKILL_LABELS
                    and not PROJECT_META_RE.match(cleaned)
                ):
                    raw_skills.append(cleaned)
        exp_entries = _parse_experience_lines(sections["experience"], "experience") + _parse_experience_lines(
            sections["projects"], "projects"
        )
        raw_skills.extend(t for entry in exp_entries for t in entry.tech)
        if not raw_skills and not sections["skills"]:
            safe_text = "\n".join(
                line for owner, line in doc.content if owner in {None, "summary", "experience", "projects"}
            )
            raw_skills.extend(sorted(known_skills(safe_text)))

        # Deduplicate while preserving original display casing.
        dedup_skills: list[str] = []
        emitted: set[str] = set()
        for item in raw_skills:
            key = skill(item) or item.casefold()
            if key and key not in emitted:
                emitted.add(key)
                dedup_skills.append(item[:200])

        edu_entries = _parse_education_lines(sections["education"])

        languages = spoken_languages(sections["languages"] or header_lines)
        certifications = certificates(sections["certifications"])
        references = [r.lstrip("•-*▪◦ ").strip()[:200] for r in sections["references"] if r.strip()][:20]

        cv = CV(
            name=name,
            email=email,
            phone=phones[:10],
            location=location,
            summary=summary,
            skills=dedup_skills[:100],
            experience=exp_entries[:50],
            education=edu_entries[:20],
            languages=list(dict.fromkeys(languages))[:20],
            certifications=certifications,
            references=references,
        )
        return cv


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
        doc = parse_sections(text)
        cv = self.parse_sections(doc)
        return cv, assess(cv, doc).overall

    def parse_sections(self, doc: Document) -> CV:
        base_cv = self.rules.parse_sections(doc)
        content = [
            (section, line) for section, line in doc.content if section in {None, "summary", "education", "experience"}
        ][:160]
        raw_lines = [line for _, line in content]
        if not raw_lines:
            return base_cv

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

        for (active_section, line_text), (role, spans) in zip(content, predictions, strict=True):
            is_bullet = bool(BULLET_PREFIX_RE.match(line_text))
            clean_line = BULLET_PREFIX_RE.sub("", line_text).strip() if is_bullet else line_text
            if active_section is None and not name and not is_bullet and (spans.get("NAME") or role == "HEADER_NAME"):
                name = (spans["NAME"][0] if spans.get("NAME") else clean_line)[:200]
            if active_section is None and not location and spans.get("LOCATION"):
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
                and not (name and clean_line.casefold().startswith(name.casefold()))
                and not EMAIL_RE.search(clean_line)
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
            if section not in doc.headings and not any((e.type == "project") == project for e in merged_exp):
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
        return merged_cv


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
        cv, report = self.parse_with_report(text)
        return cv, report.overall

    def parse_with_report(self, text: str) -> tuple[CV, Assessment]:
        doc = parse_sections(text)
        cv = (self.onnx or self.rules).parse_sections(doc)
        return cv, assess(cv, doc)
