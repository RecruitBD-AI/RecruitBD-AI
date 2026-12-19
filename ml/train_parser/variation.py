"""Training-only text views for section and boundary learning. Never rewrite canonical span annotations."""

import random
from itertools import groupby

TOPICS = (
    "regional water quality",
    "warehouse scheduling",
    "multilingual news retrieval",
    "crop yield forecasting",
    "consumer credit risk",
    "clinical appointment planning",
    "mobile payments",
    "employee retention",
    "road safety",
    "inventory management",
    "energy consumption",
    "educational games",
)
VERBS = ("Built", "Developed", "Designed", "Evaluated", "Tested", "Analyzed", "Maintained", "Improved")


def training_view(doc, seed):
    """Vary field order, prose length and wrapping independently of renderer family."""
    if doc["split"] != "train":
        raise ValueError("Augmentation is restricted to training")
    rng = random.Random(f"{seed}:{doc['id']}")
    lines = []

    def add(text, section, role="body"):
        lines.append({"text": text, "section": section, "role": role, "owner": owner})

    def wrap(text, section, role="body"):
        words = text.split()
        width = rng.randint(6, 20)
        for i in range(0, len(words), width):
            add(" ".join(words[i : i + width]), section, role if i == 0 else "body")

    for (section, owner, _), group in groupby(
        doc["lines"], lambda row: (row["section"], row["owner"], row["role"] == "heading")
    ):
        rows = list(group)
        if rows[0]["role"] == "heading":
            add(rows[0]["text"], section, "heading")
            continue
        if section in {"experience", "education", "projects"}:
            fields = [
                row
                for row in rows
                if not any("/tech/" in e["path"] or e["path"].endswith("/description") for e in row["entities"])
            ]
            rng.shuffle(fields)
            topic = rng.choice(TOPICS)
            for i, row in enumerate(fields):
                text = row["text"]
                if section == "projects" and rng.random() < 0.85:
                    text = rng.choice(
                        [
                            text.split()[0],
                            rng.choice(["Open", "Smart", "My"]) + rng.choice(["Desk", "Lab", "Works", "Hub"]),
                        ]
                    )
                    text += (
                        rng.choice([" | ", " - ", " : "])
                        + topic.title()
                        + rng.choice(["", " • Source", " Online preview"])
                    )
                add(text, section, "body" if i else "start")
            if section == "education":
                continue
            entry = doc["cv"]["experience"][int(owner.split("/")[1])]
            stack = ", ".join(entry["tech"] + rng.sample(doc["cv"]["skills"], rng.randrange(3)))
            if rng.random() < 0.5:
                add(stack, section)
                stack = ""
            for _ in range(rng.randint(1, 4)):
                text = (
                    rng.choice(["• ", "- ", ""])
                    + rng.choice(VERBS)
                    + " "
                    + rng.choice(
                        [
                            "a reporting dashboard for ",
                            "a low cost platform for ",
                            "a new method for ",
                            "data pipelines supporting ",
                        ]
                    )
                    + topic
                    + " using "
                    + rng.choice(entry["tech"])
                    + rng.choice(
                        [
                            " to reduce costs across multiple sites.",
                            " with a team of five developers.",
                            f", reducing manual effort by {rng.randint(5, 70)} percent over the previous quarter.",
                            " and presented the findings to senior management and external partners.",
                        ]
                    )
                )
                wrap(text, section)
            if stack:
                add(stack, section)
        elif section == "publications":
            for i in range(rng.randint(1, 6)):
                wrap(
                    f"[{i + 1}] A. Example, B. Example. {rng.choice(TOPICS).title()}: a comparative study of methods for {rng.choice(TOPICS)}. {rng.choice(['Journal of Applied Science', 'International Conference on Computing'])}, {rng.randint(2014, 2025)}.",
                    section,
                )
        elif section == "awards":
            for row in rows:
                wrap(
                    row["text"]
                    + " – "
                    + rng.choice(
                        ["national innovation challenge", "regional design competition", "university merit programme"]
                    ),
                    section,
                )
        else:
            for row in rows:
                add(row["text"], section, row["role"])
    return {k: doc[k] for k in ("id", "family", "language", "split")} | {"lines": lines}
