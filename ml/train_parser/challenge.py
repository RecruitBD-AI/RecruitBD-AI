"""Small, offline challenge documents; deliberately separate from training generators."""

import random

_CONTENT = (
    (
        (
            "experience",
            "Urban Harvest Cooperative",
            "Operations analyst",
            "Mapped cold-chain delays across 14 depots; introduced a weekly exception review that reduced spoiled produce while keeping small suppliers in the reporting loop.",
        ),
        (
            "experience",
            "Tern Mobility",
            "Service designer",
            "Worked with mechanics and riders to redesign repair intake, then tested the new workflow at three neighborhood workshops before documenting handover risks.",
        ),
        (
            "education",
            "North Coast Institute",
            "MSc, Applied Statistics",
            "Capstone: estimating seasonal demand from incomplete market records; graduated 2021.",
        ),
        (
            "projects",
            "Open Pantry Map",
            "Project lead",
            "Built a multilingual directory for community fridges, with an update process that volunteers could maintain without specialist software.",
        ),
    ),
    (
        (
            "experience",
            "Morrow Public Library",
            "Digital archivist",
            "Designed a consent-aware migration for oral-history recordings, preserving catalog links and access restrictions through a change of storage platform.",
        ),
        (
            "experience",
            "Cedar & Slate Studio",
            "Materials researcher",
            "Compared reclaimed timber suppliers and documented moisture, provenance, and repairability so the fabrication team could make practical sourcing decisions.",
        ),
        (
            "education",
            "Westbridge University",
            "BA, History of Science",
            "Research focused on how field notebooks were indexed and reused; completed 2019.",
        ),
        (
            "projects",
            "Sounding the Estuary",
            "Research coordinator",
            "Coordinated local musicians and ecologists for a listening exhibition; secured permissions and produced an accessible field guide.",
        ),
    ),
    (
        (
            "experience",
            "HelioGrid Services",
            "Grid reliability engineer",
            "Reviewed inverter alarms with field technicians, separated recurring sensor faults from genuine outages, and revised the escalation notes used during weekend cover.",
        ),
        (
            "experience",
            "County Water Laboratory",
            "Quality specialist",
            "Introduced a chain-of-custody checklist for river samples and investigated inconsistent readings without interrupting routine public-health testing.",
        ),
        (
            "education",
            "Lakeside Polytechnic",
            "BEng, Environmental Systems",
            "Final-year work modeled heat loss in a small district network; completed 2020.",
        ),
        (
            "projects",
            "Pump Watch",
            "Volunteer contributor",
            "Prototyped a low-bandwidth maintenance log for rural water pumps, including a paper fallback for sites without reliable connectivity.",
        ),
    ),
)

_BN = {
    "experience": "অভিজ্ঞতা",
    "education": "শিক্ষা",
    "projects": "প্রকল্প",
    "skills": "দক্ষতা",
    "references": "তথ্যসূত্র",
    "publications": "প্রকাশনা",
    "awards": "স্বীকৃতি",
    "contact": "যোগাযোগ",
}


def documents(count, seed):
    """Yield deterministic annotated examples (not intended as training data)."""
    if count < 0:
        raise ValueError("count must be non-negative")
    for index in range(count):
        rng = random.Random(f"{seed}:{index}")
        language = ("en", "bn-headings", "mixed")[index % 3]
        family = ("longform", "stacked", "chronology")[(index // 3) % 3]
        entries = list(_CONTENT[(index // 9) % len(_CONTENT)])
        rng.shuffle(entries)
        width = rng.randint(8, 19)

        def heading(section):
            if language == "bn-headings" or (language == "mixed" and rng.random() < 0.5):
                return _BN[section]
            return section.title()

        lines = [
            {
                "text": f"Candidate {index + 1} · portfolio profile",
                "section": "contact",
                "role": "start",
                "owner": "candidate",
            },
            {
                "text": f"Contact: person{index + 1}@example.test · based in a regional community",
                "section": "contact",
                "role": "body",
                "owner": "candidate",
            },
        ]
        prior = None
        for section, organization, title, description in entries:
            if section != prior:
                lines.append({"text": heading(section), "section": section, "role": "heading", "owner": None})
                prior = section
            owner = f"{section}/{index}/{len(lines)}"
            fields = [title, organization]
            if section == "experience":
                start = rng.randint(2012, 2022)
                fields.append(f"{start} – {start + 2}")
            if family == "chronology":
                fields.reverse()
            if family != "stacked":
                fields = [rng.choice([" — ", " | ", ", "]).join(fields)]
            for i, text in enumerate(fields):
                lines.append({"text": text, "section": section, "role": "body" if i else "start", "owner": owner})
            # Wrapped prose intentionally spans lines while retaining its entry owner.
            words = description.split()
            for offset in range(0, len(words), width):
                text = " ".join(words[offset : offset + width])
                if language == "mixed" and offset == 0:
                    text += " — কাজের নোট"
                lines.append({"text": text, "section": section, "role": "body", "owner": owner})
        decoys = [
            (
                "skills",
                "Tools and methods: Python, stakeholder interviews, spreadsheet models, workflow mapping, quality audits and data visualization.",
                "skills",
            ),
            (
                "publications",
                "Field Notes Quarterly — “Repair cultures in coastal towns,” 2022; vol. 9, pp. 42–58.",
                "publication",
            ),
            (
                "awards",
                "Shortlisted for the Civic Data Prize, 2023; recognition received during independent community work.",
                "award",
            ),
            ("references", f"Program Director — Community Services | referee{index}@example.test", "references"),
        ]
        rng.shuffle(decoys)
        for section, text, owner in decoys:
            lines.extend(
                [
                    {"text": heading(section), "section": section, "role": "heading", "owner": None},
                    {"text": text, "section": section, "role": "body", "owner": owner},
                ]
            )
        yield {"id": f"challenge-{seed}-{index}", "family": family, "language": language, "lines": lines}
