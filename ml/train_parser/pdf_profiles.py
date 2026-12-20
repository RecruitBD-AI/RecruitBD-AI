"""Synthetic English CV profiles for PDF parser training and evaluation."""

import random


_HEADINGS = {
    "train": {
        "experience": ("Experience", "Work history", "Career", "Employment"),
        "education": ("Education", "Academic background", "Qualifications"),
        "projects": ("Projects", "Selected work", "Project portfolio"),
        "skills": ("Skills", "Technical toolkit", "Core capabilities"),
        "awards": ("Awards", "Recognition"),
        "publications": ("Publications", "Writing"),
        "references": ("References", "Referees"),
    },
    "dev": {
        "experience": ("Professional record", "Appointments"),
        "education": ("Learning", "Credentials"),
        "projects": ("Selected initiatives", "Portfolio"),
        "skills": ("Areas of strength", "Tools and methods"),
        "awards": ("Distinctions",),
        "publications": ("Selected articles",),
        "references": ("Professional contacts",),
    },
    "test": {
        "experience": ("Career timeline", "Roles held"),
        "education": ("Studies completed", "Academic history"),
        "projects": ("Delivery highlights", "Work samples"),
        "skills": ("Methods and platforms", "Capabilities"),
        "awards": ("Honours",),
        "publications": ("Research and writing",),
        "references": ("Referees available",),
    },
}

_JOBS = (
    ("Product analyst", "Northstar Health", "healthcare"),
    ("Operations manager", "Cedar Freight", "logistics"),
    ("Research associate", "Meridian Labs", "research"),
    ("Customer success lead", "Brightpath Software", "technology"),
    ("Financial analyst", "Harborstone Credit", "finance"),
    ("Learning designer", "Open Field College", "education"),
    ("Sustainability consultant", "Evergreen Advisory", "energy"),
    ("Service designer", "Common Thread Studio", "design"),
    ("Quality engineer", "Redwood Devices", "manufacturing"),
)
_PROJECTS = (
    (
        "Referral flow redesign",
        "Mapped six handoffs and tested a simpler intake; completion rose 18 percent over one quarter.",
    ),
    (
        "Warehouse forecast",
        "Combined weekly order data into a planning model, reducing urgent replenishment requests by 22 percent.",
    ),
    (
        "Member research",
        "Interviewed 24 customers and translated recurring friction into a prioritized roadmap adopted by three teams.",
    ),
    (
        "Energy dashboard",
        "Built a monthly reporting view for 14 sites and cut manual reconciliation from two days to three hours.",
    ),
    (
        "Onboarding refresh",
        "Rewrote guidance and added task checkpoints; new team members reached independent work one week sooner.",
    ),
    ("Access review", "Audited 320 account records and helped close 41 stale permissions before the annual review."),
)
_SCHOOLS = ("Westbridge University", "Lakeview Institute", "North County College", "Ashdown School of Design")
_DEGREES = ("MSc Information Systems", "BSc Economics", "BA Communications", "Diploma in Data Analytics")
_TOOLS = ("Python", "SQL", "Excel", "Power BI", "Figma", "Jira", "R", "Tableau", "Git", "Looker")
_NEGATIVES = {
    "awards": (
        "Team appreciation note, 2022",
        "Finalist, City Innovation Challenge, 2021",
        "Quarterly peer recognition",
    ),
    "publications": ("Co-wrote the internal service review, 2023", "Guest article: Making metrics useful, 2022"),
    "references": ("References available on request", "Jordan Lee, former team lead, contact details provided later"),
}


def _split(identity):
    return ("train", "train", "train", "train", "train", "train", "train", "train", "dev", "test")[identity % 10]


def profiles(count, seed):
    """Yield deterministic annotated English CVs; count is the number of identities."""
    if count < 0:
        raise ValueError("count must be non-negative")
    for identity in range(count):
        rng = random.Random(f"{seed}:pdf-profile:{identity}")
        split = _split(identity)
        family = ("single", "sidebar")[identity % 2] if split == "train" else ("single" if split == "dev" else "print")
        style = identity % 4
        lines = []

        def emit(text, section, role, owner=None):
            # Keep the serialized line surface simple and safe for downstream tokenizers.
            text = " ".join(text.replace("\t", " ").replace("\n", " ").split())
            lines.append({"text": text, "section": section, "role": role, "owner": owner})

        name = rng.choice(
            ("Morgan Ellis", "Taylor Brooks", "Avery Chen", "Riley Patel", "Casey Morgan", "Jamie Rivera")
        )
        emit(name, "contact", "start", f"person-{identity}")
        emit(
            f"{name.lower().replace(' ', '.')}{identity}@mail.example | +1 202 555 {identity % 10000:04d} | Portland, Oregon",
            "contact",
            "body",
            f"person-{identity}",
        )

        sections = ["experience", "education", "projects", "skills", "awards", "publications", "references"]
        rng.shuffle(sections)
        # Alternate order conventions so neither sequence position nor visual family leaks the split.
        if split == "dev":
            sections = ["projects", "education", "experience", "skills", "publications", "awards", "references"]
        elif split == "test":
            sections = ["skills", "projects", "experience", "awards", "education", "references", "publications"]
        else:
            sections = sections[style:] + sections[:style]

        for section in sections:
            if section in ("awards", "publications", "references") and rng.random() < 0.24:
                continue
            if section in ("experience", "education", "projects") and rng.random() < 0.10:
                continue
            if rng.random() >= 0.13:
                heading = rng.choice(_HEADINGS[split][section])
                if style == 1:
                    heading = heading.upper()
                elif style == 2:
                    heading = heading + ":"
                emit(heading, section, "heading")

            if section == "experience":
                n = rng.randint(1, 3)
                for j in range(n):
                    title, company, industry = rng.choice(_JOBS)
                    owner = f"job-{identity}-{j}"
                    end = "Present" if j == 0 and rng.random() < 0.48 else str(2022 - j * 3)
                    start = str(int(end[:4]) - rng.randint(1, 4)) if end != "Present" else str(2021 - j * 3)
                    variants = (
                        f"{title} | {company} | {start}-{end}",
                        f"{company}, {title}, {start} to {end}",
                        f"{start} - {end}  {title}  {company}",
                    )
                    if split == "test":
                        emit(f"{company} / {start} through {end}", section, "start", owner)
                        emit(title, section, "body", owner)
                    else:
                        emit(rng.choice(variants), section, "start", owner)
                    if rng.random() < 0.75:
                        result = rng.randint(12, 34)
                        emit(
                            rng.choice(
                                (
                                    f"Led {industry} workflows across a cross-functional team; improved turnaround by {result} percent.",
                                    f"Worked with {result} colleagues in {industry} to replace manual handovers and set up a shared queue for unresolved customer requests.",
                                    f"Managed the {industry} reporting cycle for {result} branches and presented monthly figures to regional managers.",
                                )
                            ),
                            section,
                            "body",
                            owner,
                        )
                    if rng.random() < 0.56:
                        emit(
                            "Introduced a weekly review that reduced avoidable rework and clarified ownership for partner teams.",
                            section,
                            "body",
                            owner,
                        )
            elif section == "education":
                for j in range(rng.randint(1, 2)):
                    owner = f"education-{identity}-{j}"
                    emit(
                        f"{rng.choice(_DEGREES)} | {rng.choice(_SCHOOLS)} | {rng.randint(2012, 2022)}",
                        section,
                        "start",
                        owner,
                    )
                    if rng.random() < 0.55:
                        emit(
                            "Capstone examined service access using survey data and stakeholder interviews.",
                            section,
                            "body",
                            owner,
                        )
            elif section == "projects":
                for j in range(rng.randint(1, 2)):
                    owner = f"project-{identity}-{j}"
                    title, description = rng.choice(_PROJECTS)
                    emit(f"{title} | {rng.choice(('2024', '2023', '2022'))}", section, "start", owner)
                    emit(description, section, "body", owner)
            elif section == "skills":
                skills = rng.sample(_TOOLS, rng.randint(5, 8))
                emit(" | ".join(skills[:4]), section, "body", f"skills-{identity}")
                emit(" | ".join(skills[4:]), section, "body", f"skills-{identity}")
            elif section in _NEGATIVES:
                for item in rng.sample(_NEGATIVES[section], rng.randint(1, 2)):
                    emit(item, section, "body", f"{section}-{identity}-{len(lines)}")

        # Guarantee useful sequence length without adding empty or malformed labels.
        while len(lines) < 20:
            owner = f"project-{identity}-extra-{len(lines)}"
            emit(f"Service review | {rng.randint(2015, 2024)}", "projects", "start", owner)
            emit(
                f"Compared response times across {rng.randint(3, 10)} regions and proposed a shared escalation guide.",
                "projects",
                "body",
                owner,
            )
        yield {
            "id": f"pdf-{identity}",
            "identity": identity,
            "language": "en",
            "family": family,
            "split": split,
            "lines": lines,
        }
