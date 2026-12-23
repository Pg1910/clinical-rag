"""Loading: all 80 records, clean passages, and offsets that point to the right text."""
from clinical_rag.llm import read_json
from clinical_rag.notes import clean_note, load_patients, parse_reference, tidy_age
from clinical_rag.text import numbers, tokens


def test_every_record_loads():
    patients = load_patients()
    assert len(patients) == 80
    assert len({p.note for p in patients.values()}) == 80, "the same patient twice"
    assert all(p.passages and "symptoms" in p.reference for p in patients.values())


def test_passages_match_the_text_they_came_from():
    for p in load_patients().values():
        ids = [x.id for x in p.passages]
        assert len(ids) == len(set(ids))
        for x in p.passages:
            whole = p.note if x.id[0] == "N" else p.conversation
            assert whole[x.start:x.end].strip() == x.text


def test_damaged_reference_is_repaired():
    assert parse_reference('{"a": "one\ntwo", "b": ""None"}') == {"a": "one\ntwo", "b": "None"}


def test_figure_brackets_are_removed():
    assert clean_note("A lesion was seen ( and ). It grew (, ).") == "A lesion was seen. It grew."


def test_numbers_and_ages():
    assert numbers("Twenty-one days, three times, 2.50 mg") == {"21", "3", "2.5"}
    assert tidy_age("Sixteen years old") == "16 years" and tidy_age("24-day-old") == "24 days"
    assert tokens("fractures") == tokens("fracture")


def test_reply_cut_off_midway_is_still_read():
    assert read_json('{"a": [{"text": "one", "sources": ["N1"]}, {"text": "tw') == {"a": [{"text": "one", "sources": ["N1"]}]}
