from datetime import date
import pytest
from pydantic import ValidationError

from backend.matching import eligible, rank_job
from backend.normalization import (
    cities,
    degree_fields,
    degree_level,
    employment_years,
    known_skills,
    location_details,
    location_similarity,
    parse_salary_range,
    required_years,
    skill_set,
)
from backend.schemas import CV, Experience, Preferences

TODAY = date(2026, 10, 2)


def test_schema_rejects_wrong_nested_types():
    with pytest.raises(ValidationError):
        CV.model_validate({"skills": "Python"})
    with pytest.raises(ValidationError):
        CV.model_validate({"summary": None})
    with pytest.raises(ValidationError):
        CV.model_validate({"experience": [{"type": "unknown"}]})


def test_legacy_dates_are_accepted_but_serialized_consistently():
    entry = Experience.model_validate({"type": "job", "startDate": "2020-01", "endDate": "2024-01"})
    assert entry.model_dump()["start_date"] == "2020-01"
    assert "startDate" not in entry.model_dump()


def test_bangla_skills_do_not_collapse_or_match_each_other(job):
    assert skill_set(["শিক্ষাদান"]) != skill_set(["হিসাবরক্ষণ"])
    assert "" not in skill_set(["শিক্ষাদান", "!!!"])
    job = job.model_copy(update={"skills": ["হিসাবরক্ষণ"]})
    result = rank_job(CV(skills=["শিক্ষাদান"]), job, 0, 0, TODAY)
    assert result.breakdown["skill_match"] == 0


def test_related_technologies_are_not_synonyms(job):
    for candidate, required in [("JavaScript", "Node.js"), ("Dart", "Flutter"), ("SQL", "PostgreSQL")]:
        result = rank_job(CV(skills=[candidate]), job.model_copy(update={"skills": [required]}), 0, 0, TODAY)
        assert result.matched_skills == []
        assert result.breakdown["skill_match"] == 0


def test_punctuation_languages_and_city_aliases():
    assert {"c++", "c#"} <= known_skills("Experience in C++, C# and Python")
    assert cities("Chittagong") == cities("চট্টগ্রাম") == cities("Chattogram")
    assert cities("ঢাকা") == cities("Dhaka")


def test_overlaps_and_projects_do_not_inflate_employment():
    entries = [Experience(type="job", start_date="2020-01", end_date="2024-01") for _ in range(2)]
    entries.append(Experience(type="project", start_date="2010", end_date="2024"))
    years, _ = employment_years(CV(experience=entries), TODAY)
    assert 4 <= years < 4.2
    assert employment_years(CV(experience=[entries[-1]]), TODAY)[0] == 0


def test_months_bangla_and_unknown_dates():
    years, _ = employment_years(
        CV(experience=[Experience(type="job", start_date="2025-01", end_date="2025-12")]), TODAY
    )
    assert 0.9 < years <= 1.1
    years, _ = employment_years(CV(experience=[Experience(type="job", start_date="২০১৫", end_date="বর্তমান")]), TODAY)
    assert years > 11
    assert employment_years(CV(experience=[Experience(type="job", start_date="2020")]), TODAY)[0] is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("3-5 years of practical experience", 3),
        ("৩–৫ বছর অভিজ্ঞতা", 3),
        ("Minimum 4 years of relevant professional experience", 4),
        ("Age 22 to 40 years", None),
        ("Experience not mentioned", None),
        ("Freshers are encouraged", 0),
    ],
)
def test_experience_requirements(text, expected):
    assert required_years(text) == expected


def test_education_uses_degree_not_institution():
    assert degree_level("BBA") == 4
    assert degree_level("MBBS") == 4
    assert degree_fields("Bachelor of History") == set()
    assert degree_fields("BSc Electrical Engineering") == {"electrical engineering"}
    assert degree_fields("BSc Computer Science") == {"computer science"}


def test_closed_jobs_and_explicit_preferences(job):
    expired = job.model_copy(update={"deadline": date(2020, 1, 1)})
    assert not eligible(expired, Preferences(), TODAY)
    assert not eligible(job, Preferences(workplace="remote"), TODAY)
    assert eligible(job, Preferences(locations=["ঢাকা"]), TODAY)


@pytest.mark.parametrize(
    "locations,listing_location,expected",
    [
        (["Chattogram"], "Dhaka", False),
        (["Chattogram", "Unknown place"], "Dhaka", True),
        (["Dhaka"], "Unknown place", True),
        (["Unknown place"], "Dhaka", True),
        (["Unknown place"], "Different unknown place", True),
    ],
)
def test_unresolved_locations_do_not_create_hard_rejections(job, locations, listing_location, expected):
    listing = job.model_copy(update={"location": listing_location})
    assert eligible(listing, Preferences(locations=locations), TODAY) is expected


def test_unknown_requirement_is_not_free_experience_credit(job):
    result = rank_job(CV(skills=["Python"]), job, 0.7, 0.4, TODAY)
    assert result.breakdown["experience_match"] is None
    assert any("unknown" in warning for warning in result.uncertainties)


def test_bangladesh_locations_hierarchy_and_zones():
    assert cities("Gulshan-2, Dhaka") == {"dhaka"}
    assert cities("Agrabad, Chittagong") == {"chattogram"}
    assert cities("যশোর") == {"jashore"}
    assert location_similarity("Banani, Dhaka", "Uttara, Dhaka") == 1.0
    assert location_similarity("Gazipur", "Dhaka") == 0.65
    assert location_similarity("Sylhet", "Dhaka") == 0.0
    assert location_similarity("Rajshahi", "Anywhere in Bangladesh") == 1.0
    assert location_details("Anywhere in Bangladesh")[2] is True


def test_multi_sector_skills_and_prose_hygiene():
    rmg = known_skills("3 years in Garments Merchandising, BSCI compliance, and MS Excel")
    assert {"garments merchandising", "bsci", "excel"} <= rmg
    finance = known_skills("Experience in Tally Prime, VAT, LC management, and হিসাবরক্ষণ")
    assert {"tally", "vat and tax", "accounting"} <= finance
    prose = known_skills("We go to market using C++ and Python")
    assert {"c++", "python"} <= prose
    assert "c programming" not in prose and "golang" not in prose


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Tk. 50,000 - 80,000 (Monthly)", (50000, 80000)),
        ("50k - 75k BDT", (50000, 75000)),
        ("৪০,০০০ - ৬০,০০০ টাকা", (40000, 60000)),
        ("Negotiable", (None, None)),
        ("আলোচনা সাপেক্ষে", (None, None)),
    ],
)
def test_bdt_salary_parsing(raw, expected):
    assert parse_salary_range(raw) == expected


def test_missing_skill_listing_does_not_outrank_explicit_skill_match(job):
    cv = CV(skills=["Python"], location="Dhaka")
    matched_job = job.model_copy(update={"skills": ["python"]})
    empty_skill_job = job.model_copy(update={"skills": []})
    matched = rank_job(cv, matched_job, 0.7, 0.6, TODAY)
    empty = rank_job(cv, empty_skill_job, 0.7, 0.6, TODAY)
    assert empty.breakdown["skill_match"] is None
    assert matched.final_score > empty.final_score
