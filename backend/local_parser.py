"""Zero-API-cost CV parser: deterministic EN/BN rules + optional dual-head INT8 ONNX model."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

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
        "academic qualification",
        "শিক্ষাগত যোগ্যতা",
        "শিক্ষা",
    ),
    "certifications": ("certifications", "certificates", "training", "licenses", "প্রশিক্ষণ", "সার্টিফিকেশন"),
    "languages": ("languages", "language proficiency", "ভাষা", "ভাষাগত দক্ষতা"),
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
    rf"({DATE_TOKEN})\s*(?:-|–|—|to|থেকে)\s*({END_DATE_TOKEN})",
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


def _match_header_line(line: str) -> tuple[str | None, str]:
    """Detect standalone or inline section header ('Skills: Python, SQL' -> ('skills', 'Python, SQL'))."""
    stripped = line.strip().lstrip("•-*▪◦ ").strip()
    if not stripped:
        return None, ""
    if ":" in stripped:
        head, rest = stripped.split(":", 1)
        head_norm = normalize(head)
        for sec, variants in SECTION_KEYWORDS.items():
            if head_norm in variants:
                return sec, rest.strip()
        for fld, variants in INLINE_FIELD_KEYWORDS.items():
            if head_norm in variants:
                return f"field:{fld}", rest.strip()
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


def _parse_experience_lines(lines: list[str], section: str) -> list[Experience]:
    entries: list[Experience] = []
    current: dict | None = None

    for raw_line in lines:
        line = raw_line.strip().lstrip("•-*▪◦ ").strip()
        if not line or INJECTION_RE.search(line):
            continue
        ascii_line = _to_ascii_digits(line)
        date_match = DATE_RANGE_RE.search(ascii_line)
        looks_like_header = bool(date_match) or (
            section == "projects"
            and (current is None or len(line) <= 75 and (" - " in line or " | " in line or ":" in line))
        )
        if looks_like_header:
            if current is not None:
                entries.append(_finalize_experience(current, section))
            start_date = _normalize_date_str(date_match.group(1)) if date_match else ""
            end_date = _normalize_date_str(date_match.group(2)) if date_match else ""
            without_dates = (
                (ascii_line[: date_match.start()] + " " + ascii_line[date_match.end() :]).strip()
                if date_match
                else line
            )
            title, company = _split_title_company(without_dates)
            current = {
                "title": title,
                "company": company,
                "start_date": start_date,
                "end_date": end_date,
                "desc_parts": [],
            }
        else:
            if current is None:
                title, company = _split_title_company(line)
                current = {"title": title, "company": company, "start_date": "", "end_date": "", "desc_parts": []}
            else:
                current["desc_parts"].append(line)

    if current is not None:
        entries.append(_finalize_experience(current, section))
    return entries[:50]


def _finalize_experience(item: dict, section: str) -> Experience:
    description = " ".join(item["desc_parts"]).strip()[:2000]
    tech = sorted(known_skills(f"{item['title']} {description}"))[:100]
    return Experience(
        type=_infer_exp_type(item["title"], section),
        title=item["title"][:200],
        company=item["company"][:200],
        start_date=item["start_date"][:200],
        end_date=item["end_date"][:200],
        description=description,
        tech=tech,
    )


def _parse_education_lines(lines: list[str]) -> list[Education]:
    entries: list[Education] = []
    for raw_line in lines:
        line = raw_line.strip().lstrip("•-*▪◦ ").strip()
        if not line or INJECTION_RE.search(line):
            continue
        ascii_line = _to_ascii_digits(line)
        year_match = YEAR_RE.findall(ascii_line)
        year = year_match[-1] if year_match else ""
        cleaned = re.sub(r"\(?\b(?:19|20)\d{2}\b\)?", "", ascii_line).strip(" ,-|—–")
        if degree_level(line) is not None or not entries:
            parts = [p.strip() for p in re.split(r"[,|\-—–]", cleaned) if p.strip()]
            degree = parts[0][:200] if parts else cleaned[:200]
            institution = ", ".join(parts[1:])[:200] if len(parts) > 1 else ""
            entries.append(Education(degree=degree, institution=institution, year=year))
        else:
            last = entries[-1]
            if not last.institution:
                last.institution = cleaned[:200]
            if not last.year and year:
                last.year = year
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
    """Deterministic, prompt-injection-immune EN/BN CV parser (~15-30 ms, ~0 MB extra RAM)."""

    def parse_with_confidence(self, text: str) -> tuple[CV, float]:
        raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        sections: dict[str, list[str]] = {k: [] for k in SECTION_KEYWORDS}
        header_lines: list[str] = []
        inline_fields: dict[str, str] = {}
        active_section: str | None = None

        for line in raw_lines:
            if INJECTION_RE.search(line):
                continue
            tag, remainder = _match_header_line(line)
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

        safe_text = "\n".join(ln for ln in raw_lines if not INJECTION_RE.search(ln))
        email_match = EMAIL_RE.search(inline_fields.get("email", "") or safe_text)
        email = email_match.group(0)[:200] if email_match else ""
        phones = list(
            dict.fromkeys(PHONE_RE.findall(_to_ascii_digits(inline_fields.get("phone", "") + " " + safe_text)))
        )[:10]

        # Candidate name from inline field or first clean header line.
        name = inline_fields.get("name", "").strip()[:200]
        if not name:
            for candidate in header_lines[:4]:
                if EMAIL_RE.search(candidate) or PHONE_RE.search(_to_ascii_digits(candidate)):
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

        # Skills: explicit Skills section + known skills from Experience/Projects (immune to stray prose).
        raw_skills: list[str] = []
        for s_line in sections["skills"]:
            for item in re.split(r"[,;|\n•]", s_line):
                cleaned = item.strip(" -*▪◦.")
                if cleaned and len(cleaned) <= 60:
                    raw_skills.append(cleaned)
        exp_entries = _parse_experience_lines(sections["experience"], "experience") + _parse_experience_lines(
            sections["projects"], "projects"
        )
        seen_canonical = {skill(s) for s in raw_skills if skill(s)}
        for entry in exp_entries:
            for tech_item in entry.tech:
                if tech_item not in seen_canonical:
                    raw_skills.append(tech_item)
                    seen_canonical.add(tech_item)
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
            for tok in split_skills(l_line):
                languages.append(KNOWN_LANGUAGES.get(tok, tok.title()))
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
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not INJECTION_RE.search(ln)][:160]
        if not lines:
            return base_cv, base_conf

        predictions = self.predict_lines(lines)
        name = base_cv.name
        location = base_cv.location
        summary_parts: list[str] = []
        non_skill_lines = {
            line_text.casefold()
            for line_text, (role, _) in zip(lines, predictions, strict=True)
            if role in {"EXP_HEADER", "PROJECT_HEADER", "EDU_ENTRY", "HEADER_NAME", "CONTACT", "SECTION_HEADER"}
        }
        extra_skills: list[str] = []
        emitted_skills: set[str] = set()

        def _add_skill(candidate: str) -> None:
            cleaned = candidate.strip(" -*▪◦.,;:|•")
            if not cleaned or len(cleaned) > 60:
                return
            low = cleaned.casefold()
            # Filter out rule-based leaks when the neural model knows the whole line is experience/education.
            if any(
                low == nsl or re.search(r"(?<!\w)" + re.escape(low) + r"(?!\w)", nsl) for nsl in non_skill_lines
            ) and not known_skills(cleaned):
                return
            key = skill(cleaned) or low
            if key and key not in emitted_skills:
                emitted_skills.add(key)
                extra_skills.append(cleaned[:200])

        for s in base_cv.skills:
            _add_skill(s)

        neural_exp: list[Experience] = []
        neural_edu: list[Education] = []

        for line_text, (role, spans) in zip(lines, predictions, strict=True):
            if not name and (spans.get("NAME") or role == "HEADER_NAME"):
                name = (spans["NAME"][0] if spans.get("NAME") else line_text)[:200]
            if not location and spans.get("LOCATION"):
                location = spans["LOCATION"][0][:200]
            if role == "SUMMARY":
                summary_parts.append(line_text)
            if role in {"SKILL_LINE", "EXP_BODY", "SUMMARY"}:
                for s in spans.get("SKILL", []):
                    if role == "SKILL_LINE" or known_skills(s):
                        _add_skill(s)
            if role in {"EXP_HEADER", "PROJECT_HEADER"}:
                title = (spans.get("TITLE") or [""])[0]
                company = (spans.get("COMPANY") or [""])[0]
                start_d = _normalize_date_str((spans.get("DATE_START") or [""])[0]) if spans.get("DATE_START") else ""
                end_d = _normalize_date_str((spans.get("DATE_END") or [""])[0]) if spans.get("DATE_END") else ""
                if not title:
                    title, fallback_co = _split_title_company(line_text)
                    company = company or fallback_co
                neural_exp.append(
                    Experience(
                        type=_infer_exp_type(title, "projects" if role == "PROJECT_HEADER" else "experience"),
                        title=title[:200],
                        company=company[:200],
                        start_date=start_d[:200],
                        end_date=end_d[:200],
                        description="",
                        tech=sorted(known_skills(line_text))[:100],
                    )
                )
            elif role == "EXP_BODY" and neural_exp:
                prev = neural_exp[-1]
                merged_desc = (prev.description + " " + line_text).strip()[:2000]
                prev.description = merged_desc
                prev.tech = sorted(set(prev.tech) | known_skills(line_text))[:100]
            elif role == "EDU_ENTRY":
                deg = (spans.get("DEGREE") or [line_text])[0][:200]
                inst = (spans.get("INSTITUTION") or [""])[0][:200]
                yr = _to_ascii_digits((spans.get("YEAR") or [""])[0])[:200]
                neural_edu.append(Education(degree=deg, institution=inst, year=yr))

        merged_cv = CV(
            name=name,
            email=base_cv.email,
            phone=base_cv.phone,
            location=location,
            summary=(base_cv.summary or " ".join(summary_parts))[:2000],
            skills=list(dict.fromkeys(extra_skills))[:100],
            experience=(neural_exp if len(neural_exp) > len(base_cv.experience) else base_cv.experience)[:50],
            education=(neural_edu if len(neural_edu) > len(base_cv.education) else base_cv.education)[:20],
            languages=base_cv.languages,
            certifications=base_cv.certifications,
            references=base_cv.references,
        )
        conf = max(base_conf, estimate_confidence(merged_cv, lines))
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
