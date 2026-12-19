"""Regression tests for adaptive PDF line-spacing extraction."""

from backend.extraction import (
    _group_words_with_layout,
    _score_layout_candidate,
    extract_pdf_page_layout_text,
)


def test_intermediate_word_candidate_beats_joined_and_fragmented_candidates():
    class Page:
        width = 600
        height = 800

        def extract_words(self, *, x_tolerance=3.0, **_kwargs):
            if x_tolerance in (2.0, 1.5):
                return [
                    {"text": "Professional", "x0": 40, "x1": 110, "top": 100, "bottom": 110},
                    {"text": "Experience", "x0": 114, "x1": 175, "top": 100, "bottom": 110},
                    {"text": "Software", "x0": 40, "x1": 85, "top": 120, "bottom": 130},
                    {"text": "Engineer", "x0": 90, "x1": 140, "top": 120, "bottom": 130},
                ]
            if x_tolerance == 1.0:
                return [
                    {"text": char, "x0": 40 + i * 5, "x1": 44 + i * 5, "top": 100, "bottom": 110}
                    for i, char in enumerate("Professional")
                ] + [
                    {"text": "Experience", "x0": 114, "x1": 175, "top": 100, "bottom": 110},
                    {"text": "Software", "x0": 40, "x1": 85, "top": 120, "bottom": 130},
                    {"text": "Engineer", "x0": 90, "x1": 140, "top": 120, "bottom": 130},
                ]
            return [
                {"text": "ProfessionalExperience", "x0": 40, "x1": 175, "top": 100, "bottom": 110},
                {"text": "SoftwareEngineer", "x0": 40, "x1": 140, "top": 120, "bottom": 130},
            ]

    assert extract_pdf_page_layout_text(Page()) == ("Professional Experience\nSoftware Engineer")


def test_layout_scoring_uses_relative_vertical_spacing():
    compact = [
        {"text": "Heading", "top": 0, "bottom": 10, "words": 1},
        {"text": "Body", "top": 15, "bottom": 25, "words": 1},
        {"text": "Next", "top": 30, "bottom": 40, "words": 1},
    ]
    scaled = [
        {"text": "Heading", "top": 0, "bottom": 20, "words": 1},
        {"text": "Body", "top": 30, "bottom": 50, "words": 1},
        {"text": "Next", "top": 60, "bottom": 80, "words": 1},
    ]
    assert _score_layout_candidate(compact) == _score_layout_candidate(scaled)


def test_group_words_retains_layout_metadata_and_text_order():
    lines = _group_words_with_layout(
        [
            {"text": "world", "x0": 60, "top": 20, "bottom": 30},
            {"text": "Hello", "x0": 10, "top": 20, "bottom": 30},
        ]
    )
    assert lines == [
        {
            "text": "Hello world",
            "top": 20.0,
            "bottom": 30.0,
            "words": 2,
            "x0": 10.0,
            "x1": 60.0,
        }
    ]


def test_split_bold_heading_uses_font_size_alignment_and_column():
    class Page:
        width, height = 600, 800

        def extract_words(self, **kwargs):
            return [
                {
                    "text": text,
                    "x0": 30,
                    "x1": 200,
                    "top": y,
                    "bottom": y + 10,
                    "chars": [{"fontname": "Example-Bold", "size": 11}],
                }
                for y, text in [(30, "PROFESSIONAL AND"), (44, "INDUSTRY EXPERIENCE")]
            ]

    assert extract_pdf_page_layout_text(Page()) == "PROFESSIONAL AND INDUSTRY EXPERIENCE"
