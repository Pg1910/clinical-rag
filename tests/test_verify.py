"""The statement check: what it must keep and what it must remove."""
from dataclasses import replace

import pytest

from clinical_rag.notes import make_patient
from clinical_rag.verify import check, check_all, without_source_notes

NOTE = (
    "A 54-year-old man presented with pain in the left knee for three weeks. He had no fever and denied any trauma. "
    "He had been treated for hypertension with amlodipine 5 mg daily.\n"
    "On examination the left knee was swollen and tender. His temperature was 36.8 degrees. Blood tests showed a white cell count of 11.2.\n"
    "MRI of the knee revealed a tear of the medial meniscus. There was no evidence of fracture. Arthroscopic repair was performed on 12 March. "
    "He was discharged after two days and walked without pain at the six-month follow-up."
)


@pytest.fixture(scope="module")
def patient():
    return make_patient({"idx": 1, "full_note": NOTE, "conversation": "Doctor: Do you smoke?\nPatient: No, I have never smoked.", "summary_json": "{}"})


def source(patient, words):
    return next(p.id for p in patient.passages if words in p.text)


@pytest.mark.parametrize("text, words", [
    ("The patient had left knee pain for 3 weeks.", "three weeks"),
    ("There was no fever.", "no fever"),
    ("Hypertension was treated with amlodipine 5 mg daily.", "amlodipine"),
    ("MRI revealed a medial meniscus tear.", "MRI"),
    ("There was no evidence of fracture.", "no evidence"),
])
def test_true_statements_are_kept(patient, text, words):
    s, why = check(text, [source(patient, words)], patient)
    assert why is None and s.sources


@pytest.mark.parametrize("text, words, reason", [
    ("Hypertension was treated with amlodipine 10 mg daily.", "amlodipine", "number"),
    ("The patient had right knee pain for three weeks.", "three weeks", "side"),
    ("The patient had a fever.", "no fever", "negation"),
    ("There was evidence of fracture.", "no evidence", "negation"),
    ("There was fever, but no trauma.", "no fever", "negation"),
    ("The patient had no pain in the left knee.", "three weeks", "negation"),
    ("Hypertension was treated with ramipril 5 mg daily.", "amlodipine", "name"),
    ("Chest radiograph demonstrated bilateral pneumonia.", "MRI", "name"),
    ("The left knee had been painful for 5 weeks.", "three weeks", "number"),
    ("The man was discharged after treatment for hypertension.", "MRI", None),
])
def test_false_statements_are_removed(patient, text, words, reason):
    s, why = check(text, [source(patient, words)], patient)
    if reason is None:  # True, but the cited passage is the wrong one.
        assert s.corrected
    else:
        assert s is None and why == reason


def test_wrong_citation_is_corrected(patient):
    s, _ = check("MRI revealed a tear of the medial meniscus.", ["C1"], patient)
    assert s.corrected and s.sources == [source(patient, "MRI")]


def test_a_source_that_does_not_exist_never_survives(patient):
    s, _ = check("The left knee was swollen and tender.", ["N99"], patient)
    assert all(patient.passage(i) for i in s.sources)


def test_repeats_and_empty_statements_are_dropped(patient):
    n = source(patient, "MRI")
    c = check_all([{"text": "MRI revealed a medial meniscus tear.", "sources": [n]}, {"text": "A medial meniscus tear was revealed on MRI.", "sources": [n]}, {"text": "Not documented.", "sources": [n]}], patient)
    assert len(c.kept) == 1 and not c.removed


@pytest.mark.parametrize("text", ["MRI revealed a tear of the medial meniscus. Source: N3", "MRI revealed a tear of the medial meniscus [N3].", "MRI revealed a tear of the medial meniscus (Source: N3, C1)."])
def test_a_source_written_into_the_sentence_is_taken_out(patient, text):
    s, why = check(text, [source(patient, "MRI")], patient)
    assert why is None and "N3" not in s.text and "ource" not in s.text


def test_places_in_the_spine_are_not_source_notes(patient):
    patient = replace(patient, note=patient.note + " There was a disc bulge at C5 and C6.")
    for text in ("There was pain at C5 and C6.", "MRI showed a disc bulge (C5, C6)."):
        assert without_source_notes(text, ["N2", "C5", "C6"], patient) == text
    assert without_source_notes("The MRI was normal (N2).", ["N2"], patient) == "The MRI was normal."


@pytest.mark.parametrize("text", ["The MRI was normal. 1", "The MRI was normal. (N1)", "The MRI was normal (N1).", "The MRI was normal [N1].", "The MRI was normal. Source: N1", "The MRI was normal, [N1].", "The MRI was normal {N1}.", "The MRI was normal {N1, C1}.",
    "The MRI was normal. N1.", "The MRI was normal. N1, C1.", "The MRI was normal. 1N.", "The MRI was normal. 1C, 1N.", "The MRI was normal.  Source:.", "The MRI was normal C1."])
def test_every_form_of_source_note_is_taken_out(patient, text):
    assert without_source_notes(text, ["C1"], patient) == "The MRI was normal."


def test_numbers_that_matter_stay(patient):
    for text in ("The pain score was approx. 1.", "The mass measured 1.", "He took 0.25 mg.", "The temperature was 37.5C.", "Temp. 37C.", "The tumour was T2 N1.", "Pain at level C1."):
        assert without_source_notes(text, ["N1", "C1"], patient) == text


def test_opposite_directions_are_caught(patient):
    cited = [source(patient, "MRI")]
    assert check("MRI revealed a tear of the lateral meniscus.", cited, patient) == (None, "side")
    assert check("MRI revealed a tear of the medial meniscus.", cited, patient)[1] is None
