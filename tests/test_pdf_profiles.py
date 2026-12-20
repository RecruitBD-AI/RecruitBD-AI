from ml.train_parser.context_pilot import labels, owner_targets
from ml.train_parser.pdf_profiles import profiles


def test_profiles_are_deterministic_and_have_valid_annotations():
    first = list(profiles(30, 17))
    assert first == list(profiles(30, 17))
    assert first != list(profiles(30, 18))
    for doc in first:
        assert doc["language"] == "en"
        allowed = {"train": {"single", "sidebar"}, "dev": {"single"}, "test": {"print"}}
        assert doc["family"] in allowed[doc["split"]]
        assert 20 <= len(doc["lines"]) <= 48
        assert len(labels(doc)) == len(doc["lines"])
        assert len(owner_targets(doc)) == len(doc["lines"])
        assert all(set(line) == {"text", "section", "role", "owner"} for line in doc["lines"])
        assert all("\t" not in line["text"] and "\n" not in line["text"] for line in doc["lines"])
        starts = [
            line["owner"]
            for line in doc["lines"]
            if line["role"] == "start" and line["section"] in {"experience", "education", "projects"}
        ]
        assert len(starts) == len(set(starts))
        targets = owner_targets(doc)
        for i, line in enumerate(doc["lines"]):
            if line["role"] == "body" and line["section"] in {"experience", "education", "projects"}:
                assert targets[i] > 0


def test_profiles_split_by_identity_with_required_families():
    docs = list(profiles(100, 5))
    by_identity = {doc["identity"]: doc for doc in docs}
    assert len(by_identity) == 100
    assert sum(doc["split"] == "train" for doc in docs) == 80
    assert sum(doc["split"] == "dev" for doc in docs) == 10
    assert sum(doc["split"] == "test" for doc in docs) == 10
    assert {doc["family"] for doc in docs if doc["split"] == "train"} == {"single", "sidebar"}
    assert {doc["family"] for doc in docs if doc["split"] == "dev"} == {"single"}
    assert {doc["family"] for doc in docs if doc["split"] == "test"} == {"print"}
