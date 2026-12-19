from ml.train_parser.challenge import documents
from ml.train_parser.context_pilot import owner_targets


def test_challenge_is_reproducible_and_context_compatible():
    rows = list(documents(6, 17))
    assert rows == list(documents(6, 17))
    assert {row["language"] for row in rows} == {"en", "bn-headings", "mixed"}
    for doc in rows:
        assert doc["id"] and doc["family"]
        assert all(set(line) == {"text", "section", "role", "owner"} for line in doc["lines"])
        targets = owner_targets(doc)
        assert len(targets) == len(doc["lines"])
        for i, (line, target) in enumerate(zip(doc["lines"], targets, strict=True)):
            if line["section"] in {"experience", "education", "projects"} and line["role"] != "heading":
                assert target > 0
                assert doc["lines"][target - 1]["owner"] == line["owner"]
            else:
                assert target == 0


def test_challenge_includes_long_prose_and_hard_negative_sections():
    doc = next(documents(1, 4))
    assert {line["section"] for line in doc["lines"]} >= {"skills", "publications", "awards", "references"}
    assert any(len(line["text"].split()) >= 15 for line in doc["lines"])
