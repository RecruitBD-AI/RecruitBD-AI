"""Training-only examples of dates, titles and organizations outside work and degree entries."""

import random

TOPICS = (
    "urban transport",
    "nursing education",
    "rainwater collection",
    "public libraries",
    "coastal erosion",
    "open procurement",
    "construction safety",
    "adaptive learning",
    "digital inclusion",
    "thermal imaging",
)
ORGS = (
    "Bayview Foundation",
    "Regional Science Council",
    "Northern Arts Society",
    "Open Research Centre",
    "University of Eastford",
    "Park Lane Trust",
    "Lakes District Association",
)


def add_negatives(doc, seed):
    if doc["split"] != "train":
        raise ValueError("Distractors are restricted to training")
    rng = random.Random(f"negative:{seed}:{doc['id']}")
    lines = list(doc["lines"])
    sections = rng.sample(["publications", "awards", "references", "skills"], rng.randint(1, 3))
    for section in sections:
        # Insert only at section boundaries; never break an annotated entry.
        positions = [i for i in range(1, len(lines)) if lines[i - 1]["section"] != lines[i]["section"]]
        pos = rng.choice(positions + [len(lines)])
        block = []

        def emit(text, role="body"):
            block.append({"text": text, "section": section, "role": role, "owner": None})

        headings = {
            "awards": ["Fellowships and grants", "Prizes and distinctions", "Achievements"],
            "references": ["Academic contacts", "Professional referees", "Recommendations"],
            "publications": ["Published work", "Journal papers and proceedings", "Bibliography and preprints"],
            "skills": ["Core knowledge", "Tools and techniques", "Practical competencies"],
        }
        if rng.random() < 0.85:
            title = rng.choice(headings[section])
            emit(title.upper() if rng.random() < 0.5 else title, "heading")
        for j in range(rng.randint(1, 5)):
            year = rng.randint(2013, 2025)
            org = rng.choice(ORGS)
            topic = rng.choice(TOPICS)
            person = rng.choice(["D. Stone", "L. Jensen", "P. S. Wong", "Y. Nadir", "A. Scott", "M. Riley"])
            if section == "awards":
                emit(
                    rng.choice(
                        [
                            f"{year} | Graduate Travel Fellowship | {org}",
                            f"Runner-up, {org} annual showcase ({year})",
                            f"Recipient of the {org} prize for {topic}, {year}.",
                        ]
                    )
                )
                if rng.random() < 0.5:
                    emit(f"Selected from {rng.randint(20, 850)} applicants for a regional programme on {topic}.")
            elif section == "publications":
                emit(
                    rng.choice(
                        [
                            f"[{j + 1}] {person}, {rng.choice(['et al.', 'and T. Bell.'])} Progress in {topic}: a review of",
                            f"{person} ({year}). A longitudinal study of {topic} in",
                        ]
                    )
                )
                emit(f"rural communities. Journal of Applied Studies, {rng.randint(1, 40)}(2), pp. 51-68, {year}.")
                if rng.random() < 0.4:
                    emit(f"Presented at the {org} symposium, May {year}.")
            elif section == "references":
                emit(f"Dr {person} | {rng.choice(['Director', 'Senior lecturer', 'Research coordinator'])} | {org}")
                emit(f"Email: adviser{rng.randint(1, 9999)}@example.test")
            else:
                emit(
                    rng.choice(
                        [
                            "Programming: SQL, R, Python, JavaScript and Bash",
                            "Survey design, focus groups, report writing",
                            "Spreadsheets | Statistical modelling | Data visualization",
                            "Git, Docker, Linux and cloud deployment",
                        ]
                    )
                )
        if len(lines) + len(block) <= 128:
            lines[pos:pos] = block
    return {**doc, "lines": lines}
