"""Generate aligned synthetic CVs, keeping identities and rendering families in one split."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .generate_dataset import (
    BN_DIGITS,
    BN_NAMES,
    EN_NAMES,
    INSTITUTIONS_BN,
    INSTITUTIONS_EN,
    MONTHS,
    SECTOR_ROLES,
)

VERSION = "3.2.0"
FAMILIES = {"train": ("stacked", "compact", "sidebar", "timeline"), "dev": ("ledger",), "test": ("reverse", "rail")}
# Each column belongs to one rendering family. Test headings are never sampled in training.
HEADINGS = {
    "experience": (
        "Experience",
        "Work",
        "Employment",
        "Career",
        "Professional roles",
        "Where I worked",
        "Appointments",
    ),
    "education": ("Education", "Degrees", "Training", "Studies", "Qualifications", "Academic record", "My education"),
    "projects": (
        "Projects",
        "Portfolio",
        "Builds",
        "Project history",
        "Selected work",
        "Things I built",
        "Case studies",
    ),
    "skills": ("Skills", "Tools", "Expertise", "Competencies", "Toolkit", "What I use", "Capabilities"),
    "references": (
        "References",
        "Referees",
        "Contacts for reference",
        "Recommendations",
        "Professional contacts",
        "Ask about me",
        "Endorsements",
    ),
    "publications": (
        "Publications",
        "Articles",
        "Papers",
        "Bibliography",
        "Research output",
        "Selected writing",
        "Journal contributions",
    ),
    "awards": ("Awards", "Honors", "Prizes", "Recognition", "Achievements", "Distinctions", "Highlights"),
}
BN = {
    "experience": "কর্ম অভিজ্ঞতা",
    "education": "শিক্ষা",
    "projects": "প্রকল্প",
    "skills": "দক্ষতা",
    "references": "রেফারেন্স",
    "publications": "প্রকাশনা",
    "awards": "পুরস্কার",
}
TOOLS = "Python SQL Tableau Excel AutoCAD R Figma Java React Docker SPSS Git PowerBI MATLAB".split()
SECTIONS = ("contact", *HEADINGS)


def synthetic_cv(rng, identity, language):
    bn = language == "bn"
    sector = rng.choice(list(SECTOR_ROLES))
    roles = [r for r in SECTOR_ROLES[sector] if r[0].isascii()]
    skills = rng.sample(TOOLS, rng.randint(3, 8))
    addresses = [f"user{identity * 2 + i}@example.test" for i in range(2)]
    rng.shuffle(addresses)
    cv = {
        "name": f"{rng.choice(BN_NAMES if bn else EN_NAMES)} {identity}",
        "email": addresses[0],
        "phone": [f"+880100{identity:07d}"],
        "skills": skills,
        "experience": [],
        "education": [],
        "references": [addresses[1]],
    }
    for i in range(rng.randrange(4)):
        title, company, _ = rng.choice(roles)
        year = 2023 - 3 * i
        cv["experience"].append(
            {
                "type": rng.choice(["job", "internship", "freelance"]),
                "title": title,
                "company": company,
                "start_date": f"{year}-{rng.randint(1, 12):02}",
                "end_date": "Present" if not i and rng.random() < 0.5 else f"{year + 2}-06",
                "description": rng.choice(
                    ["Prepared reports for customers.", "Reviewed team performance.", "পরিকল্পনা ও বিশ্লেষণ।"]
                    if language == "mixed"
                    else ["দলের কাজ পর্যালোচনা করেছি।", "প্রতিবেদন তৈরি করেছি।"]
                    if bn
                    else ["Prepared reports for customers.", "Reviewed team performance."]
                ),
                "tech": rng.sample(skills, 2),
            }
        )
    for i in range(rng.randrange(4)):
        title = rng.choice(["Atlas", "Orchid", "Lumen", "Delta", "River", "Cedar"]) + f" {i + 1}"
        cv["experience"].append(
            {
                "type": "project",
                "title": title,
                "description": rng.choice(
                    ["তথ্য বিশ্লেষণ ও অনুসন্ধান।", "নতুন প্রতিবেদন তৈরি করেছি।"]
                    if bn
                    else ["Built a searchable catalogue.", "Automated monthly reporting.", "Reviewed team performance."]
                ),
                "tech": rng.sample(skills, rng.randint(1, 3)),
            }
        )
    for i in range(rng.randint(1, 3)):
        cv["education"].append(
            {
                "degree": rng.choice(roles)[2] if i == 0 else ("HSC" if i == 1 else "SSC"),
                "institution": rng.choice(INSTITUTIONS_BN if bn else INSTITUTIONS_EN),
                "year": str(2022 - 3 * i),
            }
        )
    return sector, cv


def render(cv, family, language, rng):
    """Entity paths point to canonical values even when surface dates or spacing differ."""
    column = [f for group in FAMILIES.values() for f in group].index(family)
    lines = []
    noisy = rng.random() < 0.35
    bn = language == "bn"
    style = rng.randrange(4)

    def date(value):
        if value == "Present":
            return "বর্তমান" if bn else value
        year, month = value.split("-")
        return (value, f"{month}/{year}", f"{MONTHS[int(month) - 1]}. {year}", f"{MONTHS[int(month) - 1]} {year}")[
            style
        ]

    def emit(section, role, parts, owner=None):
        text = ""
        spans = []
        for path, value in parts:
            if text:
                text += rng.choice([" | ", " — ", ", ", "  "])
            if bn and path and path.split("/")[-1] in {"start_date", "end_date", "year"}:
                value = value.translate(BN_DIGITS)
            if noisy and rng.random() < 0.18 and "@" not in value:
                value = value.replace(" ", "", 1)
            if path:
                spans.append({"start": len(text), "end": len(text) + len(value), "path": path})
            text += value
        side = family in {"rail", "sidebar"} and section in {"skills", "references", "education"}
        lines.append(
            {
                "text": text,
                "section": section,
                "role": role,
                "owner": owner,
                "entities": spans,
                "column": int(side),
                "bold": rng.random() < (0.8 if role in {"heading", "start"} else 0.08),
            }
        )

    emit("contact", "start", [("name", cv["name"])], "candidate")
    emit("contact", "body", [("email", cv["email"]), ("phone/0", cv["phone"][0])], "candidate")
    groups = {key: [] for key in HEADINGS}
    for i, item in enumerate(cv["experience"]):
        groups["projects" if item["type"] == "project" else "experience"].append((f"experience/{i}", item))
    groups["education"] = [(f"education/{i}", e) for i, e in enumerate(cv["education"])]
    order = list(groups)
    rng.shuffle(order)
    if family in {"rail", "sidebar"}:
        order.sort(key=lambda s: s in {"skills", "references", "education"})
    for section in order:
        if section in {"experience", "education", "projects"} and not groups[section]:
            continue
        if section in {"awards", "publications"} and rng.random() < 0.45:
            continue
        heading = HEADINGS[section][column]
        if bn or (language == "mixed" and rng.random() < 0.5):
            heading = ("", "আমার ", "মূল ", "প্রধান ", "অন্যান্য ", "নির্বাচিত ", "উল্লেখযোগ্য ")[column] + BN[section]
        if rng.random() > 0.17:
            emit(section, "heading", [(None, rng.choice([heading, heading.upper(), heading + ":"]))])
        if section == "skills":
            parts = [(f"skills/{i}", v) for i, v in enumerate(cv["skills"])]
            for offset in range(0, len(parts), 3):
                emit(section, "body", parts[offset : offset + 3], "skills")
        elif section == "references":
            emit(section, "body", [("references/0", cv["references"][0])], "references/0")
        elif section in {"publications", "awards"}:
            for i in range(rng.randint(1, 3)):
                label = rng.choice(
                    ["Workshop", "Journal", "Proceedings"]
                    if section == "publications"
                    else ["Finalist", "Scholarship", "Gold medal"]
                )
                emit(section, "body", [(None, f"{label} {rng.choice(cv['skills'])}, {rng.randint(2016, 2025)}")])
        for root, item in groups[section]:
            fields = []
            for key in ("title", "company", "degree", "institution", "year", "start_date", "end_date"):
                if key in item:
                    val = item[key]
                    fields.append((f"{root}/{key}", date(val) if key.endswith("_date") else val))
            if family in {"timeline", "rail"}:
                fields = fields[-1:] + fields[:-1] if section == "education" else fields[2:] + fields[:2]
            elif family in {"reverse", "ledger"} and len(fields) > 1:
                fields[0], fields[1] = fields[1], fields[0]
            width = {"stacked": 1, "compact": 4, "sidebar": 2, "timeline": 2, "ledger": 3, "reverse": 1, "rail": 4}[
                family
            ]
            for idx in range(0, len(fields), width):
                line = fields[idx : idx + width]
                if idx == 0 and section == "experience" and item["type"] != "job":
                    line = [(f"{root}/type", item["type"]), *line]
                emit(section, "body" if idx else "start", line, root)
            if "tech" in item:
                emit(section, "body", [(root + "/description", item["description"])], root)
                emit(section, "body", [(f"{root}/tech/{j}", v) for j, v in enumerate(item["tech"])], root)
    return lines


def documents(count, seed):
    if count < 10 or count > 10_000_000 or count % 2:
        raise ValueError("Use an even number of documents between 10 and 10,000,000")
    for identity in range(count // 2):
        rng = random.Random(f"{seed}:{identity}")
        split = ("test", "dev", "train", "train", "train", "train", "train", "train", "train", "train")[identity % 10]
        language = rng.choice(["en", "bn", "mixed"])
        sector, cv = synthetic_cv(rng, identity, language)
        for view in range(2):
            family = FAMILIES[split][(identity + view) % len(FAMILIES[split])]
            yield {
                "id": f"{identity}-{view}",
                "identity": identity,
                "split": split,
                "language": language,
                "sector": sector,
                "family": family,
                "cv": cv,
                "lines": render(cv, family, language, rng),
            }


def generate(path, count, seed):
    path.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    hashes = {s: hashlib.sha256() for s in FAMILIES}

    with ExitStack() as stack:
        files = {s: stack.enter_context(gzip.open(path / f"{s}.jsonl.gz", "wb", compresslevel=1)) for s in FAMILIES}
        for doc in documents(count, seed):
            split = doc["split"]
            row = (json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            files[split].write(row)
            hashes[split].update(row)
            counts[split] += 1
    manifest = {
        "version": VERSION,
        "seed": seed,
        "counts": counts,
        "families": FAMILIES,
        "sha256_uncompressed": {s: h.hexdigest() for s, h in hashes.items()},
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(generate(args.output, args.count, args.seed))
