"""Conservative rules: unknown facts are not fabricated qualifications."""

import calendar
from datetime import date, datetime
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata

from .schemas import CV

DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
TAXONOMY_DIR = Path(__file__).resolve().parent / "data" / "taxonomy"

# Short/ambiguous terms accepted in explicit skill lists but excluded from noisy prose extraction.
PROSE_STOP_SKILLS = {"c", "go", "r", "ca", "ie", "lc", "hr", "qa", "ml", "dl", "bi", "it"}


def bd_today() -> date:
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("Asia/Dhaka")).date()


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).translate(DIGITS).casefold()
    value = "".join(c if unicodedata.category(c)[0] in {"L", "N", "M"} or c in "+#. " else " " for c in value)
    return " ".join(value.split())


@lru_cache(maxsize=1)
def _load_skills_taxonomy() -> tuple[dict[str, str], set[str], dict[str, set[str]], re.Pattern]:
    raw = json.loads((TAXONOMY_DIR / "skills_taxonomy.json").read_text(encoding="utf-8"))
    aliases = {normalize(k): normalize(v) for k, v in raw["aliases"].items() if normalize(k) and normalize(v)}
    known = set(aliases.values())
    sector_map: dict[str, set[str]] = {}
    for sector, items in raw["sectors"].items():
        canonical_items = {aliases.get(normalize(item), normalize(item)) for item in items if normalize(item)}
        sector_map[sector] = canonical_items
        known |= canonical_items
    prose_terms = sorted(
        (term for term in (known | set(aliases)) if term and term not in PROSE_STOP_SKILLS and len(term) >= 2),
        key=len,
        reverse=True,
    )
    pattern = re.compile(r"(?<![\w+#])(?:" + "|".join(re.escape(term) for term in prose_terms) + r")(?![\w+#])")
    return aliases, known, sector_map, pattern


@lru_cache(maxsize=1)
def _load_locations_taxonomy() -> tuple[dict[str, str], dict[str, str], dict[str, str], list[str], re.Pattern]:
    raw = json.loads((TAXONOMY_DIR / "bangladesh_locations.json").read_text(encoding="utf-8"))
    district_to_division: dict[str, str] = {}
    alias_to_district: dict[str, str] = {}
    for district, info in raw["districts"].items():
        canonical = normalize(district)
        division = normalize(info["division"])
        district_to_division[canonical] = division
        alias_to_district[canonical] = canonical
        for alias in info.get("aliases", []):
            norm_alias = normalize(alias)
            if norm_alias:
                alias_to_district[norm_alias] = canonical
    for zone, parent in raw.get("zones", {}).items():
        norm_zone = normalize(zone)
        norm_parent = normalize(parent)
        if norm_zone and norm_parent in district_to_division:
            alias_to_district[norm_zone] = norm_parent
    division_aliases: dict[str, str] = {}
    for division, variants in raw.get("divisions", {}).items():
        canonical_div = normalize(division)
        for variant in variants:
            norm_var = normalize(variant)
            if norm_var:
                division_aliases[norm_var] = canonical_div
    anywhere_phrases = [normalize(phrase) for phrase in raw.get("anywhere_phrases", []) if normalize(phrase)]
    all_terms = sorted(set(alias_to_district) | set(division_aliases), key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(term) for term in all_terms) + r")(?!\w)")
    return district_to_division, alias_to_district, division_aliases, anywhere_phrases, pattern


def skill(value: str) -> str:
    aliases, _, _, _ = _load_skills_taxonomy()
    value = normalize(value)
    return aliases.get(value, value)


def skill_set(values: list[str]) -> set[str]:
    return {s for value in values if (s := skill(value))}


def known_skills(text: str) -> set[str]:
    aliases, _, _, pattern = _load_skills_taxonomy()
    normalized = normalize(text)
    if not normalized:
        return set()
    return {aliases.get(match.group(0), match.group(0)) for match in pattern.finditer(normalized)}


def skill_sectors(skills: set[str]) -> set[str]:
    _, _, sector_map, _ = _load_skills_taxonomy()
    return {sector for sector, members in sector_map.items() if skills & members}


def split_skills(raw: str) -> set[str]:
    return skill_set([x.strip() for x in re.split(r"[,;\n|]", raw) if x.strip()])


def parse_deadline(raw: str) -> date | None:
    raw = raw.translate(DIGITS).strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            pass
    return None


def parse_month(raw: str, *, end: bool, today: date) -> date | None:
    raw = raw.translate(DIGITS).casefold().strip()
    if end and raw in {"present", "current", "ongoing", "বর্তমান", "চলমান"}:
        return today
    if not raw:
        return None
    try:
        for fmt in ("%Y-%m-%d", "%Y-%m", "%b %Y", "%B %Y"):
            try:
                parsed = datetime.strptime(raw, fmt).date()
                if fmt != "%Y-%m-%d" and end:
                    parsed = date(parsed.year, parsed.month, calendar.monthrange(parsed.year, parsed.month)[1])
                return min(parsed, today) if end else parsed if parsed <= today else None
            except ValueError:
                pass
        # A year alone does not justify inventing eleven extra months.
        if re.fullmatch(r"(?:19|20)\d{2}", raw):
            parsed = date(int(raw), 1, 1)
            return min(parsed, today) if end else parsed if parsed <= today else None
    except ValueError:
        pass
    return None


def employment_years(cv: CV, today: date) -> tuple[float | None, list[str]]:
    intervals = []
    unknown = False
    warnings = []
    employment = [e for e in cv.experience if e.type != "project"]
    for e in employment:
        start = parse_month(e.start_date, end=False, today=today)
        end = parse_month(e.end_date, end=True, today=today)
        if not start or not end or end < start:
            unknown = True
            continue
        if any(
            re.fullmatch(r"(?:19|20)\d{2}", value.translate(DIGITS).strip()) for value in (e.start_date, e.end_date)
        ):
            warnings.append("Employment dates contain year-only precision; duration is approximate.")
        intervals.append((start.toordinal(), end.toordinal() + 1))
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    if unknown:
        warnings.append("Some employment durations are unknown; known duration is a lower bound.")
    if employment and not intervals:
        return None, warnings
    years = sum(end - start for start, end in merged) / 365.2425
    return round(years, 2), list(dict.fromkeys(warnings))


DEGREES = [
    (6, r"(?<!\w)(?:ph\.?d|doctorate|পিএইচডি)(?!\w)"),
    (5, r"(?<!\w)(?:master\w*|m\.?sc|m\.?eng|mba|m\.?com|m\.?a|llm|স্নাতকোত্তর|মাস্টার্স|এমবিএ)(?!\w)"),
    (4, r"(?<!\w)(?:bachelor\w*|b\.?sc|bba|b\.?com|b\.?a|mbbs|bds|llb|honou?rs|স্নাতক|অনার্স)(?!\w)"),
    (3, r"(?<!\w)(?:diploma|ডিপ্লোমা)(?!\w)"),
    (2, r"(?<!\w)(?:hsc|higher secondary|উচ্চ মাধ্যমিক|এইচএসসি)(?!\w)"),
    (1, r"(?<!\w)(?:ssc|secondary|মাধ্যমিক|এসএসসি)(?!\w)"),
]
FIELDS = {
    "computer science": ("computer science", "cse", "software engineering", "information technology", "কম্পিউটার বিজ্ঞান"),
    "electrical engineering": ("electrical", "eee", "electronics", "ইলেকট্রিক্যাল"),
    "mechanical engineering": ("mechanical", "মেকানিক্যাল"),
    "civil engineering": ("civil engineering", "সিভিল"),
    "textile engineering": ("textile", "apparel", "টেক্সটাইল"),
    "industrial engineering": ("industrial and production", "ipe", "industrial engineering"),
    "business": ("business administration", "bba", "mba", "marketing", "management", "finance"),
    "accounting": ("accounting", "হিসাববিজ্ঞান"),
    "economics": ("economics", "অর্থনীতি"),
    "pharmacy": ("pharmacy", "b.pharm", "m.pharm", "ফার্মেসি"),
    "medicine": ("mbbs", "medicine", "মেডিসিন"),
    "nursing": ("nursing", "নার্সিং"),
    "law": ("llb", "llm", "law", "আইন"),
}


def degree_level(text: str) -> int | None:
    text = normalize(text)
    return next((level for level, pattern in DEGREES if re.search(pattern, text)), None)


def degree_fields(text: str) -> set[str]:
    text = normalize(text)
    return {
        field
        for field, variants in FIELDS.items()
        if any(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text) for v in variants)
    }


def required_degree(text: str) -> int | None:
    text = normalize(text)
    if any(word in text for word in ("preferred", "advantage", "অগ্রাধিকার")):
        return None  # Ambiguous mandatory versus preferred requirements need review.
    levels = [level for level, pattern in DEGREES if re.search(pattern, text)]
    return min(levels) if levels and re.search(r"(?<!\w)(?:or|অথবা)(?!\w)", text) else max(levels, default=None)


def required_years(text: str, *, dedicated: bool = False) -> float | None:
    text = text.translate(DIGITS).casefold()
    if re.search(r"(?:no experience required|freshers? (?:are )?(?:welcome|encouraged)|অভিজ্ঞতা প্রয়োজন নেই)", text):
        return 0.0
    number = r"(\d+(?:\.\d+)?)"
    unit = r"(?:years?|yrs?|বছর|বৎসর)"
    span = number + r"\s*(?:\+|(?:-|–|—|to|থেকে)\s*\d+(?:\.\d+)?)?\s*" + unit
    patterns = [
        span + r"\s+(?:(?:of|relevant|practical|professional|work|working)\s+){0,5}(?:experience|অভিজ্ঞতা)",
        r"(?:experience|অভিজ্ঞতা)\s*[:\-]?\s*(?:(?:of|at least|minimum)\s+)?" + span,
        r"(?:at least|minimum|min\.?|ন্যূনতম)\s+" + span + r".{0,35}(?:experience|অভিজ্ঞতা)",
    ]
    if dedicated:
        patterns.append(span)
    values = [float(m.group(1)) for pattern in patterns for m in re.finditer(pattern, text)]
    return min(values) if values else None


def parse_salary_range(raw: str) -> tuple[int | None, int | None]:
    """Parse monthly BDT salary bounds from English/Bangla Bdjobs salary strings."""
    text = unicodedata.normalize("NFKC", raw or "").translate(DIGITS).casefold().strip()
    if not text or any(word in text for word in ("negotiable", "আলোচনা সাপেক্ষে", "not mentioned")):
        return None, None
    amounts: list[int] = []
    # Match values with explicit 'k'/'thousand'/'হাজার' multiplier or >= 1,000 BDT numbers.
    for match in re.finditer(r"(?<!\w)(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)\s*(k|thousand|হাজার)?(?!\w)", text):
        num_str = match.group(1).replace(",", "")
        unit = match.group(2)
        try:
            value = float(num_str)
        except ValueError:
            continue
        if unit:
            amount = int(round(value * 1000))
        else:
            amount = int(round(value))
            # Skip plausible non-salary integers like years (1990-2035) or tiny counts (<3000 BDT).
            if amount < 3000:
                continue
        if 3_000 <= amount <= 10_000_000:
            amounts.append(amount)
    if not amounts:
        return None, None
    return min(amounts), max(amounts)


def location_details(text: str) -> tuple[set[str], set[str], bool]:
    """Return (canonical_districts, canonical_divisions, is_anywhere_in_bd)."""
    district_to_division, alias_to_district, division_aliases, anywhere_phrases, pattern = _load_locations_taxonomy()
    normalized = normalize(text)
    if not normalized:
        return set(), set(), False
    is_anywhere = any(phrase in normalized for phrase in anywhere_phrases)
    districts: set[str] = set()
    divisions: set[str] = set()
    for match in pattern.finditer(normalized):
        token = match.group(0)
        if token in division_aliases:
            divisions.add(division_aliases[token])
        elif token in alias_to_district:
            district = alias_to_district[token]
            districts.add(district)
            divisions.add(district_to_division[district])
    return districts, divisions, is_anywhere


def cities(text: str) -> set[str]:
    districts, _, _ = location_details(text)
    return districts


def location_similarity(candidate_location: str, job_location: str) -> float | None:
    """Hierarchical Bangladesh location fit: district (1.0) > division (0.65) > mismatch (0.0)."""
    cand_districts, cand_divisions, cand_anywhere = location_details(candidate_location)
    job_districts, job_divisions, job_anywhere = location_details(job_location)
    if job_anywhere or cand_anywhere:
        return 1.0
    if not (cand_districts or cand_divisions) or not (job_districts or job_divisions):
        return None
    if cand_districts & job_districts:
        return 1.0
    if cand_divisions & job_divisions:
        return 0.65
    return 0.0
