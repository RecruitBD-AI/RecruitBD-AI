"""Extract contact details from candidate header material only."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+\b")
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_REF_RE = re.compile(r"(?i)\b(?:references?|referees?|recommendations?|supervisors?|co-authors?)\b|রেফারেন্স")
_CANDIDATE_RE = re.compile(r"(?i)\b(?:candidate|my|personal|applicant)\b|নিজের|প্রার্থী")


def _email_candidates(text: str) -> list[str]:
    return [match.group(0).strip(".,;:")[:200] for match in _EMAIL_RE.finditer(text)]


def _phone_candidates(text: str) -> list[str]:
    text = text.translate(_DIGITS)
    # Candidates must begin with a phone-like prefix; this excludes years,
    # dates, and arbitrary long numeric identifiers.
    pattern = re.compile(r"(?<!\w)(?:\+\s*\d|00880|8801|00\s*\d|0\s*\d)(?:[\d\s().\-]{5,22}\d)(?!\w)")
    output: list[str] = []
    for match in pattern.finditer(text):
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if not digits:
            continue
        if digits.startswith("00880"):
            canonical = "+" + digits[2:]
        elif digits.startswith("880"):
            canonical = "+" + digits
        elif digits.startswith("01") and len(digits) == 11:
            canonical = "+88" + digits
        elif raw.lstrip().startswith(("+", "00")) and 8 <= len(digits) <= 15:
            canonical = "+" + (digits[2:] if digits.startswith("00") else digits)
        else:
            continue
        # Bangladesh mobile numbers are +8801 followed by nine digits.
        if canonical.startswith("+880") and not re.fullmatch(r"\+8801[3-9]\d{8}", canonical):
            continue
        if canonical not in output:
            output.append(canonical)
    return output


def extract_contacts(header_lines: list[str], inline_fields: dict[str, str]) -> tuple[str, list[str]]:
    """Return candidate email and phones from pre-section lines and trusted fields.

    Explicit candidate/personal labels win. Reference blocks are ignored, and
    unlabelled values are only accepted from the supplied pre-section header
    or trusted extracted fields.
    """
    lines = [line.strip() for line in header_lines if line and line.strip()]
    safe_lines = [line for line in lines if not _REF_RE.search(line)]

    sources = safe_lines + [v for k, v in inline_fields.items() if k in {"email", "phone"} and not _REF_RE.search(v)]
    prioritized = sorted(sources, key=lambda line: not _CANDIDATE_RE.search(line))
    email = next((value for line in prioritized for value in _email_candidates(line)), "")
    phones = list(dict.fromkeys(value for line in sources for value in _phone_candidates(line)))
    return email, phones
