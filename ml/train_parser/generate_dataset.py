"""Generate bilingual (EN/BN/Banglish) synthetic CVs with exact line-role and character-span BIO ground truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from backend.local_parser import LINE_LABELS
from backend.normalization import _load_skills_taxonomy

EN_NAMES = [
    "Tanvir Ahmed",
    "Nusrat Jahan",
    "Rafiqul Islam",
    "Farhana Akter",
    "Mahmudul Hasan",
    "Sadia Afrin",
    "Ashraful Alam",
    "Tasnim Tabassum",
    "Kamrul Islam",
    "Mehedi Hasan",
    "Nabila Rahman",
    "Shafiqul Alam",
]
BN_NAMES = [
    "তানভীর আহমেদ",
    "নুসরাত জাহান",
    "রফিকুল ইসলাম",
    "ফারহানা আক্তার",
    "মাহমুদুল হাসান",
    "সাদিয়া আফরিন",
    "মেহেদী হাসান",
    "নাফিসা রহমান",
]
BD_LOCATIONS_EN = [
    "Dhaka, Bangladesh",
    "Gulshan-2, Dhaka",
    "Uttara, Dhaka",
    "Mirpur, Dhaka",
    "Chattogram",
    "Gazipur",
    "Sylhet",
    "Rajshahi",
    "Khulna",
    "Narayanganj",
    "Cumilla",
]
BD_LOCATIONS_BN = ["ঢাকা", "চট্টগ্রাম", "গাজীপুর", "সিলেট", "রাজশাহী", "খুলনা", "কুমিল্লা"]

SECTOR_ROLES: dict[str, list[tuple[str, str, str]]] = {
    "software_it": [
        ("Software Engineer", "Brain Station 23", "B.Sc. in Computer Science & Engineering"),
        ("Backend Developer", "Pathao Ltd", "B.Sc. in Software Engineering"),
        ("Full Stack Developer", "bKash Limited", "B.Sc. in CSE"),
        ("DevOps Engineer", "Chaldal Ltd", "B.Sc. in Computer Science"),
    ],
    "data_ai": [
        ("ML Engineer", "ShopUp", "M.Sc. in Data Science"),
        ("Data Analyst", "Grameenphone Ltd", "B.Sc. in Statistics"),
    ],
    "banking_finance": [
        ("Accounts Executive", "City Bank PLC", "MBA in Accounting"),
        ("Financial Analyst", "BRAC Bank PLC", "BBA in Finance"),
        ("অ্যাকাউন্টস এক্সিকিউটিভ", "মেঘনা ট্রেডিং লিমিটেড", "এমবিএ (হিসাববিজ্ঞান)"),
    ],
    "rmg_textiles": [
        ("Senior Merchandiser", "Apex Apparels Ltd", "B.Sc. in Textile Engineering"),
        ("IE Executive", "DBL Group", "B.Sc. in Industrial & Production Engineering"),
        ("Quality Assurance Officer", "Ha-Meem Group", "Diploma in Textile Engineering"),
    ],
    "engineering": [
        ("Civil Engineer", "Bashundhara Group", "B.Sc. in Civil Engineering"),
        ("Electrical Engineer", "Walton Hi-Tech Industries", "B.Sc. in EEE"),
        ("Mechanical Engineer", "PRAN-RFL Group", "B.Sc. in Mechanical Engineering"),
    ],
    "sales_marketing_creative": [
        ("Digital Marketing Executive", "10 Minute School", "BBA in Marketing"),
        ("Territory Sales Officer", "Unilever Bangladesh", "BBA"),
        ("UI/UX Designer", "Shikho Technologies", "B.A. in Graphic Design"),
    ],
    "hr_ngo_healthcare_edu": [
        ("HR Executive", "Square Pharmaceuticals", "MBA in HRM"),
        ("M&E Officer", "BRAC", "MSS in Economics"),
        ("Lecturer", "Dhaka International University", "M.A. in English"),
        ("সহকারী শিক্ষক", "মডেল স্কুল এন্ড কলেজ", "স্নাতকোত্তর"),
    ],
}

INSTITUTIONS_EN = [
    "BUET",
    "University of Dhaka",
    "North South University",
    "BRAC University",
    "BUTEX",
    "CUET",
    "RUET",
    "KUET",
    "IUT",
    "East West University",
]
INSTITUTIONS_BN = ["ঢাকা বিশ্ববিদ্যালয়", "চট্টগ্রাম বিশ্ববিদ্যালয়", "রাজশাহী বিশ্ববিদ্যালয়", "বাংলাদেশ প্রকৌশল বিশ্ববিদ্যালয়"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BN_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def _make_line(text: str, role: str, spans: list[tuple[str, str]] | None = None) -> dict:
    assert role in LINE_LABELS
    entities = []
    cursor = 0
    for snippet, label in spans or []:
        if not snippet:
            continue
        idx = text.find(snippet, cursor)
        if idx == -1:
            idx = text.find(snippet)
        if idx != -1:
            entities.append({"start": idx, "end": idx + len(snippet), "label": label})
            cursor = idx + len(snippet)
    return {"text": text, "line_role": role, "entities": entities}


SKILL_CATEGORIES = [
    "Languages",
    "Frontend",
    "Backend",
    "Databases and ORM",
    "Tools and Testing",
    "Frameworks",
    "Cloud & DevOps",
]
PROJECT_SUBTITLES = [
    "Full-Stack AI Chat Application",
    "Ride-Pooling Web Application",
    "Healthcare Web Application",
    "E-Commerce Microservices Platform",
    "Inventory & Accounting Portal",
    "Real-Time Analytics Dashboard",
    "Garments Costing & TNA Tracker",
]
PROJECT_BULLETS = [
    "Built a web interface and REST API for user workflows, saved history, account settings, and role-based access control.",
    "Implemented JWT authentication, refresh-token rotation, input validation, and encrypted provider credentials.",
    "Prevented race conditions with atomic SQL transactions and added automated unit and integration tests.",
    "Delivered production pipelines utilizing {skills} with automated CI checks and documentation.",
]
COURSEWORK_LIST = [
    "Data Structures",
    "Object Oriented Programming",
    "Databases",
    "Operating Systems",
    "Networking",
    "Artificial Intelligence",
    "Machine Learning",
    "Software Engineering",
]


def synthesize_cv_example(rng: random.Random, sector_map: dict[str, set[str]], idx: int) -> dict:
    lang = rng.choices(["en", "bn", "banglish"], weights=[0.55, 0.25, 0.20])[0]
    sector = rng.choice(list(SECTOR_ROLES.keys()))
    sector_skills = sorted(sector_map.get(sector, {"excel", "python"}))
    picked_skills = rng.sample(sector_skills, k=min(len(sector_skills), rng.randint(5, 12)))

    name = rng.choice(BN_NAMES if lang == "bn" else EN_NAMES)
    loc = rng.choice(BD_LOCATIONS_BN if lang == "bn" else BD_LOCATIONS_EN)
    email = f"candidate{idx}@example.com"
    phone = (
        f"+88017{rng.randint(10000000, 99999999)}"
        if rng.random() < 0.7
        else f"018{rng.randint(10, 99)}-{rng.randint(100000, 999999)}"
    )
    headerless = rng.random() < 0.18
    modern_layout = lang != "bn" and rng.random() < 0.45

    lines: list[dict] = []
    # Optional metadata header ("Last updated in Nov 2026") so model learns it is OTHER, never HEADER_NAME/EXP_HEADER.
    if modern_layout and rng.random() < 0.5:
        lines.append(_make_line(f"Last updated in {rng.choice(MONTHS)} {rng.randint(2024, 2026)}", "OTHER"))

    if lang == "bn" and rng.random() < 0.45:
        lines.append(_make_line(f"নাম: {name}", "HEADER_NAME", [(name, "NAME")]))
        lines.append(_make_line(f"অবস্থান: {loc} | {phone}", "CONTACT", [(loc, "LOCATION")]))
    elif modern_layout:
        handle = name.lower().replace(" ", "")
        lines.append(_make_line(name, "HEADER_NAME", [(name, "NAME")]))
        lines.append(
            _make_line(
                f"{loc} | {email} | {phone} | github.com/{handle} | linkedin.com/in/{handle}",
                "CONTACT",
                [(loc, "LOCATION")],
            )
        )
    else:
        lines.append(_make_line(name, "HEADER_NAME", [(name, "NAME")]))
        lines.append(_make_line(f"{loc} | {email} | {phone}", "CONTACT", [(loc, "LOCATION")]))

    # Summary (sometimes wrapped across 2 lines)
    role_title, company, degree = rng.choice(SECTOR_ROLES[sector])
    if not headerless:
        lines.append(_make_line("সারসংক্ষেপ" if lang == "bn" else "Summary", "SECTION_HEADER"))
    if lang == "bn":
        sum_text = f"{role_title} হিসেবে {loc} এলাকায় কাজ করার অভিজ্ঞতা রয়েছে।"
        lines.append(_make_line(sum_text, "SUMMARY", [(role_title, "TITLE"), (loc, "LOCATION")]))
    elif modern_layout:
        line1 = f"Computer Science student and {role_title} building full-stack applications with {', '.join(picked_skills[:3])}."
        line2 = f"Project experience includes REST APIs, relational databases, and automated testing based in {loc}."
        lines.append(_make_line(line1, "SUMMARY", [(role_title, "TITLE")] + [(s, "SKILL") for s in picked_skills[:3]]))
        lines.append(_make_line(line2, "SUMMARY", [(loc, "LOCATION")]))
    else:
        sum_text = f"Detail-oriented {role_title} based in {loc} experienced with {', '.join(picked_skills[:3])}."
        lines.append(_make_line(sum_text, "SUMMARY", [(role_title, "TITLE"), (loc, "LOCATION")]))

    # Skills (either flat or RenderCV multi-category lines like 'Languages: ...', 'Frontend: ...')
    if not headerless:
        lines.append(_make_line("দক্ষতা" if lang == "bn" else "Technical Skills", "SECTION_HEADER"))
    if modern_layout:
        chunks = [picked_skills[i : i + 3] for i in range(0, len(picked_skills), 3)]
        cats = rng.sample(SKILL_CATEGORIES, k=min(len(SKILL_CATEGORIES), len(chunks)))
        for cat, chunk in zip(cats, chunks, strict=False):
            skill_line = f"{cat}: {', '.join(chunk)}"
            lines.append(_make_line(skill_line, "SKILL_LINE", [(s, "SKILL") for s in chunk]))
    else:
        sep = rng.choice([", ", " | ", " • "])
        skill_line = sep.join(picked_skills)
        if rng.random() < 0.35:
            prefix = "দক্ষতা: " if lang == "bn" else "Skills: "
            skill_line = prefix + skill_line
        lines.append(_make_line(skill_line, "SKILL_LINE", [(s, "SKILL") for s in picked_skills]))

    # Experience (0-2 entries; students/freshers often have 0 jobs and 2-3 projects)
    has_jobs = not (modern_layout and rng.random() < 0.35)
    if has_jobs:
        if not headerless:
            lines.append(_make_line("কাজের অভিজ্ঞতা" if lang == "bn" else "Work Experience", "SECTION_HEADER"))
        for job_i in range(rng.randint(1, 2)):
            t_role, t_comp, _ = rng.choice(SECTOR_ROLES[sector])
            start_yr = rng.randint(2018, 2023)
            end_yr = min(2026, start_yr + rng.randint(1, 3))
            if lang == "bn":
                s_tok = str(start_yr).translate(BN_DIGITS)
                e_tok = "বর্তমান" if job_i == 0 else str(end_yr).translate(BN_DIGITS)
                hdr = f"{t_role}, {t_comp} ({s_tok} - {e_tok})"
                body = f"{', '.join(picked_skills[:2])} ব্যবহার করে প্রকল্প ও দৈনন্দিন কার্যক্রম পরিচালনা।"
            else:
                s_tok = f"{rng.choice(MONTHS)} {start_yr}" if rng.random() < 0.6 else f"{start_yr}-0{rng.randint(1, 9)}"
                e_tok = "Present" if job_i == 0 and rng.random() < 0.7 else f"{rng.choice(MONTHS)} {end_yr}"
                fmt = rng.choice(["at", "pipe", "dash"])
                if fmt == "at":
                    hdr = f"{t_role} at {t_comp} ({s_tok} - {e_tok})"
                elif fmt == "pipe":
                    hdr = f"{t_role} | {t_comp} | {s_tok} – {e_tok}"
                else:
                    hdr = f"{t_role} - {t_comp} ({s_tok} to {e_tok})"
                body = f"• Delivered production workflows utilizing {', '.join(picked_skills[:3])}."
            lines.append(
                _make_line(
                    hdr,
                    "EXP_HEADER",
                    [(t_role, "TITLE"), (t_comp, "COMPANY"), (s_tok, "DATE_START"), (e_tok, "DATE_END")],
                )
            )
            lines.append(_make_line(body, "EXP_BODY", [(s, "SKILL") for s in picked_skills[:2]]))

    # Projects (RenderCV multi-line style OR compact style)
    if modern_layout or rng.random() < 0.5:
        if not headerless:
            lines.append(_make_line("Projects", "SECTION_HEADER"))
        n_proj = rng.randint(2, 3) if modern_layout else 1
        for p_idx in range(n_proj):
            sub = rng.choice(PROJECT_SUBTITLES)
            proj_title = (
                f"Project{p_idx + 1} - {sub}"
                if modern_layout
                else f"{sector.replace('_', ' ').title()} Automation Platform"
            )
            p_skills = rng.sample(picked_skills, k=min(len(picked_skills), rng.randint(3, 6)))
            if modern_layout:
                lines.append(_make_line(proj_title, "PROJECT_HEADER", [(proj_title, "TITLE")]))
                lines.append(_make_line(", ".join(p_skills), "SKILL_LINE", [(s, "SKILL") for s in p_skills]))
                bullet = rng.choice(PROJECT_BULLETS).format(skills=", ".join(p_skills[:3]))
                lines.append(_make_line(f"• {bullet}", "EXP_BODY"))
                lines.append(_make_line(f"• Repository: project-{p_idx + 1}", "OTHER"))
            else:
                lines.append(
                    _make_line(f"{proj_title} ({', '.join(p_skills[:2])})", "PROJECT_HEADER", [(proj_title, "TITLE")])
                )

    # Education (both single-line and 2-line RenderCV style with CGPA + coursework bullets)
    if not headerless:
        lines.append(_make_line("শিক্ষাগত যোগ্যতা" if lang == "bn" else "Education", "SECTION_HEADER"))
    inst = rng.choice(INSTITUTIONS_BN if lang == "bn" else INSTITUTIONS_EN)
    grad_yr = str(rng.randint(2015, 2025))
    grad_tok = grad_yr.translate(BN_DIGITS) if lang == "bn" and rng.random() < 0.5 else grad_yr
    if modern_layout:
        start_ed = rng.randint(2019, 2023)
        inst_line = f"{inst} – {loc} Jan {start_ed} – present"
        lines.append(_make_line(inst_line, "EDU_ENTRY", [(inst, "INSTITUTION"), (str(start_ed), "YEAR")]))
        lines.append(_make_line(degree, "EDU_ENTRY", [(degree, "DEGREE")]))
        lines.append(_make_line(f"• CGPA: {rng.uniform(3.2, 3.98):.2f}", "OTHER"))
        cw = ", ".join(rng.sample(COURSEWORK_LIST, k=4))
        lines.append(_make_line(f"• Relevant coursework: {cw}", "OTHER"))
    else:
        edu_line = f"{degree}, {inst}, {grad_tok}"
        lines.append(_make_line(edu_line, "EDU_ENTRY", [(degree, "DEGREE"), (inst, "INSTITUTION"), (grad_tok, "YEAR")]))

    # Languages (both inline and RenderCV proficiency lines)
    if modern_layout:
        if not headerless:
            lines.append(_make_line("Languages", "SECTION_HEADER"))
        lines.append(_make_line("English: Fluent in speaking and writing", "LANG_LINE"))
        lines.append(_make_line("Bengali: Native", "LANG_LINE"))
        lines.append(_make_line(f"{name} – 1/1", "OTHER"))
    elif rng.random() < 0.6:
        lines.append(_make_line("Languages: English, Bangla" if lang != "bn" else "ভাষা: বাংলা, ইংরেজি", "LANG_LINE"))

    return {"id": f"cv-{idx:05d}", "language": lang, "sector": sector, "lines": lines}


def generate_dataset(output_dir: Path, count: int = 3600, seed: int = 42) -> dict:
    rng = random.Random(seed)
    _, _, sector_map, _ = _load_skills_taxonomy()
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for idx in range(count):
        record = synthesize_cv_example(rng, sector_map, idx)
        bucket = int(hashlib.sha256(f"{seed}:{idx}".encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else "val" if bucket < 90 else "test"
        splits[split].append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, items in splits.items():
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        summary[name] = len(items)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate bilingual EN/BN CV parsing training data.")
    parser.add_argument("--output-dir", type=Path, default=Path("work/parser_dataset"))
    parser.add_argument("--count", type=int, default=3600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(generate_dataset(args.output_dir, count=args.count, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
