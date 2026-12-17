from backend.scraper import adapt


def test_source_adapter_preserves_missing_experience_and_cleans_html():
    row = adapt(
        {
            "JobId": 101,
            "JobTitle": "<b>Developer</b>",
            "CompnayName": "Company",
            "AdditionJobRequirements": "<p>At least 3 years of experience</p>",
        }
    )
    assert row["job_id"] == "101" and row["job_title"] == "Developer"
    assert row["experience"] == ""  # No invented zero; contextual fallback happens in the indexer.
    assert row["additional_requirements"] == "At least 3 years of experience"
