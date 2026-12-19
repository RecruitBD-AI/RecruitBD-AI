from backend.parsing.contacts import extract_contacts


def test_header_contact_precedes_generic_inline_reference_values():
    email, phones = extract_contacts(
        ["Candidate: Example Person", "Email: candidate@example.test | +880 1712-345 678"],
        {"email": "referee@example.test", "phone": "+8801712345678"},
    )
    assert email == "candidate@example.test"
    assert phones == ["+8801712345678"]


def test_bangla_digits_and_local_bd_phone_normalize_and_deduplicate():
    email, phones = extract_contacts(
        ["যোগাযোগ: ০১৭১২ ৩৪৫৬৭৮", "Mobile: +৮৮০ ১৭১২ ৩৪৫৬৭৮"],
        {},
    )
    assert email == ""
    assert phones == ["+8801712345678"]


def test_reference_lines_are_ignored_and_international_phone_is_supported():
    email, phones = extract_contacts(
        ["Candidate: person@example.test", "References: referee@example.test +1 (212) 555-0199"],
        {"email": "other@example.test", "phone": "+1 212 555 0199"},
    )
    assert email == "person@example.test"
    assert phones == ["+12125550199"]


def test_dates_and_non_phone_numbers_are_not_returned():
    email, phones = extract_contacts(["Graduated in 2024; GPA 3.75; 12/05/2022"], {})
    assert email == ""
    assert phones == []


def test_candidate_labeled_inline_email_beats_unlabeled_header_email():
    email, phones = extract_contacts(
        ["alternate@example.test"],
        {"email": "Candidate: owner@example.test"},
    )
    assert email == "owner@example.test"
    assert phones == []
