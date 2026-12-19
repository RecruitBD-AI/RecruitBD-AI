from backend.schemas import CV
from eval.cv_field_metrics import score_fields


def test_scores_annotated_fields_and_omits_unannotated_ones():
    cv = CV.model_validate(
        {
            "name": "Mira Solano",
            "email": "mira.solano@example.test",
            "phone": ["+880 1700-555-019"],
            "experience": [
                {
                    "type": "job",
                    "title": "Platform Engineer",
                    "start_date": "2021-03",
                    "end_date": "2024-08",
                    "description": "Built a data ingestion platform.",
                    "tech": ["Python", "Kafka", "PostgreSQL"],
                },
                {
                    "type": "project",
                    "title": "Cedar Index",
                    "description": "Implemented a multilingual search index.",
                    "tech": ["Python", "SQLite"],
                },
            ],
            "education": [{"degree": "M.Eng. Computer Systems", "institution": "Meridian Institute", "year": "2021"}],
            "certifications": ["Cloud Operations Associate (2022)"],
        }
    )
    expected = {
        "contact": {"name": "Mira Solano", "email": "mira.solano@example.test", "phone": ["+880 1700-555-019"]},
        "employment": [
            {
                "type": "job",
                "title": "Platform Engineer",
                "start_date": "2021-03",
                "end_date": "2024-08",
                "description": "data ingestion platform",
                "tech": ["python", "kafka", "postgresql"],
            }
        ],
        "projects": [
            {
                "type": "project",
                "title": "Cedar Index",
                "description": "multilingual search index",
                "tech": ["python", "sqlite"],
            }
        ],
        "education": [{"degree": "M.Eng. Computer Systems", "institution": "Meridian Institute", "year": "2021"}],
        "certificates": ["Cloud Operations Associate (2022)"],
        "confidence_reliability": {"threshold": 0.7, "high": True},
    }

    scores = score_fields(cv, expected, confidence=0.91)
    assert scores["contact"] == {"name": True, "email": True, "phone": True}
    assert scores["employment_entry_f1"] == 1.0
    assert scores["employment_start_date_match"] == 1.0
    assert scores["employment_end_date_match"] == 1.0
    assert scores["employment_description_match"] == 1.0
    assert scores["employment_technology_match"] == 1.0
    assert scores["projects_entry_f1"] == 1.0
    assert scores["education_entry_f1"] == 1.0
    assert scores["certificates_f1"] == 1.0
    assert scores["confidence_reliable"] is True


def test_misowned_contact_and_misleading_confidence_are_detected():
    cv = CV.model_validate({"name": "Candidate", "email": "referee@example.test"})
    scores = score_fields(
        cv,
        {
            "contact": {"name": "Candidate", "email": "candidate@example.test"},
            "confidence_reliability": {"threshold": 0.7, "high": False},
        },
        confidence=0.95,
    )
    assert scores["contact"] == {"name": True, "email": False}
    assert scores["confidence_reliable"] is False


def test_phone_digits_duplicates_and_technology_aliases_are_normalized_one_to_one():
    cv = CV.model_validate(
        {
            "phone": ["+৮৮০ (১৭০০) ৫৫৫-০১৯"],
            "experience": [
                {"type": "job", "title": "Analyst", "company": "Northstar", "start_date": "2020", "tech": ["Postgres"]},
                {
                    "type": "job",
                    "title": "Analyst",
                    "company": "Meridian",
                    "start_date": "2022",
                    "tech": ["PostgreSQL"],
                },
            ],
        }
    )
    scores = score_fields(
        cv,
        {
            "contact": {"phone": ["+880 1700-555-019"]},
            "employment": [
                {"type": "job", "title": "Analyst", "company": "Meridian", "start_date": "2022", "tech": ["postgres"]},
                {
                    "type": "job",
                    "title": "Analyst",
                    "company": "Northstar",
                    "start_date": "2020",
                    "tech": ["PostgreSQL"],
                },
            ],
        },
    )
    assert scores["contact"]["phone"] is True
    assert scores["employment_entry_f1"] == 1.0
    assert scores["employment_company_match"] == 1.0
    assert scores["employment_start_date_match"] == 1.0
    assert scores["employment_technology_match"] == 1.0
    assert "employment_description_match" not in scores


def test_duplicate_experience_entries_reduce_entry_f1():
    cv = CV.model_validate(
        {
            "experience": [
                {"type": "job", "title": "Analyst"},
                {"type": "job", "title": "Analyst"},
            ]
        }
    )
    scores = score_fields(cv, {"employment": [{"type": "job", "title": "Analyst"}]})
    assert scores["employment_entry_f1"] == 0.6667
