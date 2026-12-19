"""Regressions for employment metadata and education reconstruction."""

from backend.local_parser import _parse_education_lines, _parse_experience_lines


def test_experience_date_and_technology_metadata_on_following_lines():
    entries = _parse_experience_lines(
        [
            "Industry collaboration Alpha",
            "Jan 2021 - Dec 2021",
            "Technologies: Python, FastAPI",
            "Industry collaboration Beta",
            "2022 - Present",
            "Tech Stack: PostgreSQL, Docker",
            "Research Assistant",
            "Mar 2020 - Feb 2021",
        ],
        "experience",
    )

    assert len(entries) == 3
    assert [(entry.start_date, entry.end_date) for entry in entries] == [
        ("2021-01", "2021-12"),
        ("2022", "Present"),
        ("2020-03", "2021-02"),
    ]
    assert {"Python", "FastAPI"} <= set(entries[0].tech)
    assert {"PostgreSQL", "Docker"} <= set(entries[1].tech)
    assert all("Technologies:" not in entry.description for entry in entries)


def test_education_year_on_following_line_belongs_to_degree():
    entries = _parse_education_lines(
        [
            "B.Sc. in Computer Science, Example University",
            "2020 - 2024",
            "M.Sc. in Data Science, Example Institute",
            "2024 - 2026",
            "Higher Secondary Certificate, Example College",
            "2018",
        ]
    )

    assert len(entries) == 3
    assert [entry.degree for entry in entries] == [
        "B.Sc. in Computer Science",
        "M.Sc. in Data Science",
        "Higher Secondary Certificate",
    ]
    assert [entry.institution for entry in entries] == [
        "Example University",
        "Example Institute",
        "Example College",
    ]
    assert [entry.year for entry in entries] == ["2020 - 2024", "2024 - 2026", "2018"]


def test_dated_collaboration_and_client_metadata_pair_with_headings():
    entries = _parse_experience_lines(
        [
            "Industry Collaboration",
            "Industry Collaboration: Example Org, Bangladesh | July 2026\u2013Present",
            "Client Project",
            "Client Project: Example Client | October 2026\u2013November 2026",
        ],
        "experience",
    )

    assert len(entries) == 2
    assert [entry.title for entry in entries] == ["Industry Collaboration", "Client Project"]
    assert [entry.company for entry in entries] == ["Example Org", "Example Client"]
    assert [(entry.start_date, entry.end_date) for entry in entries] == [
        ("2026-07", "Present"),
        ("2026-10", "2026-11"),
    ]
    assert [entry.type for entry in entries] == ["freelance", "freelance"]


def test_education_years_in_gpa_lines_and_comma_in_degree():
    entries = _parse_education_lines(
        [
            "Bachelor of Science, Computer Science | Example University",
            "CGPA: 3.44/4.00 | Expected Graduation: April 2027",
            "Higher Secondary Certificate | Example College",
            "GPA: 4.75/5.00 | 2021",
        ]
    )

    assert len(entries) == 2
    assert entries[0].degree == "Bachelor of Science, Computer Science"
    assert entries[0].institution == "Example University"
    assert entries[0].year == "April 2027"
    assert entries[1].institution == "Example College"
    assert entries[1].year == "2021"
