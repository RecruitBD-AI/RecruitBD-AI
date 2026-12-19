"""Identify CV sections once for both the local decoder and the optional encoder."""

from dataclasses import dataclass, field
import re

from ..normalization import normalize
from ..project_roles import BULLET

HEADINGS = {
    "summary": (
        "summary",
        "professional summary",
        "career objective",
        "objective",
        "profile",
        "professional profile",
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
        "technical expertise",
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
        "professional and industry experience",
        "industry experience",
        "industrial attachments",
        "industrial attachment",
        "internships",
        "relevant experience",
        "professional work experience",
        "অভিজ্ঞতা",
        "কাজের অভিজ্ঞতা",
        "কর্মঅভিজ্ঞতা",
        "পেশাগত অভিজ্ঞতা",
    ),
    "projects": (
        "projects",
        "key projects",
        "personal projects",
        "academic projects",
        "selected projects",
        "academic and personal projects",
        "research projects",
        "project experience",
        "প্রকল্প",
    ),
    "education": (
        "education",
        "educational qualification",
        "educational qualifications",
        "academic background",
        "educational background",
        "academic qualification",
        "academic qualifications",
        "education and qualifications",
        "education history",
        "শিক্ষাগত যোগ্যতা",
        "শিক্ষা",
    ),
    "certifications": (
        "certifications",
        "certificates",
        "training",
        "licenses",
        "courses and certificates",
        "courses and certifications",
        "training and certifications",
        "licenses and certifications",
        "professional certifications",
        "প্রশিক্ষণ",
        "সার্টিফিকেশন",
    ),
    "languages": (
        "languages",
        "language",
        "language skills",
        "language proficiency",
        "spoken languages",
        "ভাষা",
        "ভাষাগত দক্ষতা",
    ),
    "research": ("research", "research interests", "research experience", "গবেষণা"),
    "publications": ("publications", "selected publications", "research publications", "প্রকাশনা"),
    "awards": ("awards", "honors and awards", "honours and awards", "achievements", "awards and achievements"),
    "leadership": ("leadership", "leadership and community engagement", "leadership experience"),
    "volunteering": ("volunteering", "volunteer experience", "community service", "voluntary work"),
    "other": ("interests", "hobbies", "extracurricular activities", "declaration", "additional information"),
    "references": (
        "reference",
        "references",
        "professional references",
        "academic references",
        "referee",
        "referees",
        "personal references",
        "reference contacts",
        "professional referees",
        "রেফারেন্স",
        "তথ্যসূত্র",
    ),
    "contact": (
        "contact",
        "contact details",
        "contact information",
        "personal details",
        "personal information",
        "যোগাযোগ",
        "ব্যক্তিগত তথ্য",
    ),
}
FIELDS = {
    "name": ("name", "full name", "নাম", "নামের বিবরণ"),
    "location": ("location", "address", "present address", "city", "অবস্থান", "ঠিকানা"),
    "email": ("email", "e-mail", "ইমেইল"),
    "phone": ("phone", "mobile", "contact", "cell", "ফোন", "মোবাইল"),
}
LANGUAGES = {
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
SPOKEN = re.compile(r"(?<!\w)(?:" + "|".join(LANGUAGES) + r")(?!\w)")


def _key(value: str) -> str:
    # Some PDF text layers merge adjacent words or space out individual letters.
    return normalize(value.replace("&", " and ")).replace(" ", "")


SECTION_INDEX = {_key(alias): section for section, aliases in HEADINGS.items() for alias in aliases}
FIELD_INDEX = {_key(alias): name for name, aliases in FIELDS.items() for alias in aliases}


@dataclass
class Document:
    sections: dict[str, list[str]] = field(default_factory=lambda: {key: [] for key in HEADINGS})
    header: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    headings: set[str] = field(default_factory=set)
    # Ordered content retains section ownership for neural span filtering.
    content: list[tuple[str | None, str]] = field(default_factory=list)
    non_reference_lines: list[str] = field(default_factory=list)


def _heading(line: str, active: str | None) -> tuple[str | None, str]:
    head, colon, rest = line.partition(":")
    if len(head) > 75:
        return None, ""
    key = _key(BULLET.sub("", head))
    section = SECTION_INDEX.get(key)
    if BULLET.match(head) and section != "references":
        return None, ""
    if section == "contact" and active == "references":
        return None, ""
    if colon and rest.strip() and key in FIELD_INDEX:
        return None, ""
    if colon and active in {"projects", "experience"} and key in {"technologies", "coreskills", "technicalskills"}:
        return None, ""
    if colon and section == "languages" and active in {"skills", "projects", "experience"}:
        if not SPOKEN.search(normalize(rest)):
            return None, ""
    return section, rest.strip()


def segment(lines: list[str]) -> Document:
    doc = Document()
    active = None
    for line in lines:
        line = line.replace("：", ":").strip()
        section, value = _heading(line, active)
        active = section or active
        if active != "references":
            doc.non_reference_lines.append(line)
        if section:
            doc.headings.add(section)
            if not value:
                continue
            line = value
        if active in {None, "contact"}:
            key, sep, value = BULLET.sub("", line).partition(":")
            inline = FIELD_INDEX.get(_key(key)) if sep else None
            if inline and value.strip():
                if inline in {"email", "phone"} and inline in doc.fields:
                    doc.fields[inline] += " | " + value.strip()
                else:
                    doc.fields.setdefault(inline, value.strip())
                continue
            doc.header.append(line)
        else:
            doc.sections[active].append(line)
        doc.content.append((active, line))
    return doc


def certificates(lines: list[str]) -> list[str]:
    result = []
    for line in lines:
        # A row of parallel course | issuer pairs is common in compact two-column layouts.
        parts = [s.strip() for s in BULLET.sub("", line).split("|") if s.strip()]
        if len(parts) >= 4 and len(parts) % 2 == 0:
            result.extend(f"{name} | {issuer}"[:200] for name, issuer in zip(parts[::2], parts[1::2], strict=True))
        elif parts:
            result.append(" | ".join(parts)[:200])
    return result[:30]


def spoken_languages(lines: list[str]) -> list[str]:
    found = []
    for line in lines:
        for match in SPOKEN.finditer(normalize(line)):
            label = LANGUAGES[match[0]]
            if label in {"Bengali", "Bangla"} and {"Bengali", "Bangla"}.intersection(found):
                continue
            if label not in found:
                found.append(label)
    return found
