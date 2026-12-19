import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.config import Settings
from backend.local_parser import LocalCVParserEngine, parse_sections
from backend.parsing.confidence import assess
from backend.providers import HybridParser
from backend.schemas import CV
from eval.cv_parse_eval import evaluate_fixtures


def test_compact_headings_and_inline_technologies_have_distinct_scopes():
    text = (
        "Example Student\nCONTACT INFORMATION\nEmail: student@example.test\nMobile: 01700 555019\n"
        "PROFESSIONALANDINDUSTRYEXPERIENCE\nCoordinator | Example Lab\n2022 - 2024\n"
        "Technologies: SQLite, Python.\n"
        "ACADEMIC & PERSONAL PROJECTS\nStudy Hall | Booking platform\n"
        "• Built a reservation system.\nTechnologies: React, Redis.\n"
        "Lab Desk | Equipment inventory\n• Created an inventory.\nTechnologies: Vue, PostgreSQL.\n"
        "TECHNICALSKILLS\nLanguages: Python, Java\n"
        "COURSESANDCERTIFICATES\nSystems | Example Academy | Analytics | Training Centre\n"
        "HONORS AND AWARDS\nFirst place | Sample contest\nLEADERSHIP AND COMMUNITY ENGAGEMENT\nLeader\n"
        "LANGUAGES\nEnglish: Fluent Bengali (Bangla): Native\nRESEARCH INTERESTS\nJapanese literature\n"
        "PUBLICATIONS\nAn unrelated paper on fraud.\nREFERENCES\nContact Details\n"
        "Name: Referee Example\nEmail: referee@example.test\nPhone: 01900 000000"
    )
    cv, report = LocalCVParserEngine().parse_with_report(text)
    assert cv.name == "Example Student"
    assert (cv.email, cv.phone) == ("student@example.test", ["+8801700555019"])
    assert [e.type for e in cv.experience] == ["job", "project", "project"]
    assert [e.tech for e in cv.experience] == [["SQLite", "Python"], ["React", "Redis"], ["Vue", "PostgreSQL"]]
    assert cv.certifications == ["Systems | Example Academy", "Analytics | Training Centre"]
    assert cv.languages == ["English", "Bengali"]
    assert "Java" in cv.skills and "Leader" not in cv.skills
    assert not report.issues


def test_missing_candidate_contacts_stay_empty_when_referees_have_contacts():
    cv, _ = LocalCVParserEngine().parse_with_confidence(
        "Applicant Example\nSkills: Java, Kotlin\n• References: Referee Name\n"
        "Email: private@example.test\nMobile: +880 1700 111111"
    )
    assert not cv.email and not cv.phone
    assert any("private@example.test" in s for s in cv.references)


def test_field_checks_lower_confidence_despite_high_coverage():
    doc = parse_sections(
        "Applicant Example\ncandidate@example.test\nSkills: Python, Django\n"
        "Experience\nCoordinator | Example, 2021 – Present\n"
        "Projects\nAccess Toolkit\nTechnologies: Python, Redis\n"
        "Education\nBSc | Example College\n2020\nReferences\nEmail: referee@example.test"
    )
    cv = CV(
        name="Applicant Example",
        email="referee@example.test",
        skills=["Python", "Django"],
        experience=[{"type": "project", "title": "Access Toolkit"}],
        education=[{"degree": "BSc", "institution": "Example College"}],
    )
    report = assess(cv, doc)
    assert report.overall < 0.55
    assert report.issues == {
        "email": "contact_outside_candidate_header",
        "experience": "unparsed_section",
        "projects": "missing_stack",
        "education": "missing_years",
    }
    assert report.fields["skills"] == 1 and report.fields["email"] == 0


def test_damaged_text_and_skill_cap_are_flagged():
    doc = parse_sections("Summary\n" + ("WordsThatWereJoinedIntoOneUnbrokenStringByExtraction\n" * 5))
    report = assess(CV(skills=[f"skill-{i}" for i in range(100)]), doc)
    assert report.issues == {"extraction": "joined_words", "skills": "skill_limit_reached"}


def test_hybrid_repairs_only_one_uncertain_section(tmp_path):
    parser = HybridParser(Settings(_env_file=None, parser_provider="hybrid", parser_model_dir=tmp_path))
    calls = []

    async def repair(text):
        calls.append(text)
        return CV(
            name="Unrelated",
            email="unexpected@example.test",
            skills=["Rust"],
            education=[{"degree": "Foundation Certificate", "institution": "Sample Centre", "year": "2023"}],
        )

    parser.fallback = SimpleNamespace(parse=repair)
    cv = asyncio.run(
        parser.parse(
            "Sample Candidate\nuser@example.test\nTechnical Skills\nPython, Django\n"
            "Experience\nTester at Example (2020 - 2021)\n"
            "Education\nFoundation Certificate, Sample Centre, 2023\nReferences\nPhone: +8801712345678"
        )
    )
    assert calls == ["EDUCATION\nFoundation Certificate, Sample Centre, 2023"]
    assert cv.name == "Sample Candidate" and cv.email == "user@example.test"
    assert "Rust" not in cv.skills and cv.education[0].year == "2023"
    assert cv.experience[0].title == "Tester"


def test_hybrid_full_retry_withholds_reference_block_and_keeps_local_contacts(tmp_path):
    parser = HybridParser(Settings(_env_file=None, parser_provider="hybrid", parser_model_dir=tmp_path))

    async def repair(text):
        assert "referee" not in text and "111111" not in text
        return CV(name="Updated", email="referee@example.test", phone=["+8801700111111"])

    parser.fallback = SimpleNamespace(parse=repair)
    cv = asyncio.run(parser.parse("Candidate\nown@example.test\nReferences: referee@example.test\nPhone: 01700111111"))
    assert cv.name == "Updated" and cv.email == "own@example.test" and cv.phone == []


def test_pdf_eval_rejects_remote_provider_before_reading_any_document(tmp_path):
    fixtures = tmp_path / "cases.json"
    fixtures.write_text(json.dumps([{"name": "private", "pdf_path": "missing.pdf"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="local-only"):
        asyncio.run(evaluate_fixtures(fixtures, Settings(_env_file=None, parser_provider="hybrid")))


def test_private_fixture_resolves_pdf_locally_and_reports_only_scores(tmp_path, monkeypatch):
    fixtures = tmp_path / "cases.json"
    fixtures.write_text(
        json.dumps(
            [
                {
                    "name": "private-01",
                    "pdf_path": "private.pdf",
                    "expected_fields": {
                        "contact": {"email": "candidate@example.test"},
                        "confidence_reliability": {"threshold": 0.55, "high": False},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_extract(path, extension, pages, chars):
        assert path == (tmp_path / "private.pdf").resolve()
        assert (extension, pages, chars) == ("pdf", 20, 30000)
        return "Candidate Example\ncandidate@example.test\nReferences\nEmail: other@example.test"

    monkeypatch.setattr("eval.cv_parse_eval.extract_text", fake_extract)
    settings = Settings(_env_file=None, parser_provider="local", parser_model_dir=tmp_path)
    report = asyncio.run(evaluate_fixtures(fixtures, settings))
    assert report["confidence_threshold_agreement"] == 1
    assert report["cases"][0]["field_metrics"]["contact"]["email"]
    assert "@example.test" not in json.dumps(report)
