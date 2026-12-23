"""Questions with known answers, made from the dataset's own structured summaries.

The summaries were written by GPT-4 from the same notes and are never searched or
shown to the model, so they can be used to mark the results. A passage counts as
holding the answer when it has at least 60% of the answer's meaningful words.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from clinical_rag.notes import Patient, clean_value
from clinical_rag.text import tokens

COVER = 0.6


@dataclass(frozen=True)
class Question:
    patient: str
    kind: str
    text: str
    answer: str
    relevant: tuple[str, ...]


def covered(fact: str, text_tokens: set[str]) -> bool:
    want = set(tokens(fact))
    return bool(want) and len(want & text_tokens) / len(want) >= COVER


def is_tuning(patient_id: str) -> bool:
    """A fixed 30% of the patients is used to choose settings and left out of the scores."""
    return int(hashlib.sha256(patient_id.encode()).hexdigest(), 16) % 10 < 3


def _items(ref: dict, key: str) -> list[dict]:
    v = ref.get(key)
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else [v] if isinstance(v, dict) else []


def raw_pairs(ref: dict) -> list[tuple[str, str, str]]:
    out = [("Reason for visit", "Why did the patient come to the hospital?", clean_value(ref.get("visit motivation")))]
    hist = ref.get("patient medical history")
    if isinstance(hist, dict):
        out.append(("History", "What is the patient's past medical history?", clean_value(hist.get("physiological context"))))
    for s in _items(ref, "symptoms"):
        if n := clean_value(s.get("name of symptom")):
            out += [("Symptoms", f"Where was the {n.lower()} located?", clean_value(s.get("location"))), ("Symptoms", f"When did the {n.lower()} start?", clean_value(s.get("time")))]
    for e in _items(ref, "medical examinations"):
        if n := clean_value(e.get("name")):
            out.append(("Examination", f"What did the {n.lower()} show?", clean_value(e.get("result"))))
    for t in _items(ref, "diagnosis tests"):
        if n := clean_value(t.get("test")):
            out += [("Tests", f"What did the {n} show?", clean_value(t.get("result"))), ("Tests", f"What condition did the {n} point to?", clean_value(t.get("condition")))]
    for s in _items(ref, "surgeries"):
        if n := clean_value(s.get("Type")):
            out += [("Surgery", f"Why was the {n.lower()} performed?", clean_value(s.get("reason"))), ("Surgery", f"What was the outcome of the {n.lower()}?", clean_value(s.get("outcome")))]
    for t in _items(ref, "treatments"):
        if n := clean_value(t.get("name")):
            out += [("Treatment", f"Why was {n.lower()} given?", clean_value(t.get("reason for taking"))), ("Treatment", f"How did the patient respond to {n.lower()}?", clean_value(t.get("reaction to treatment"))), ("Treatment", f"What dose of {n.lower()} was given?", clean_value(t.get("dosage")))]
    d = ref.get("discharge")
    if isinstance(d, dict):
        out += [("Follow-up", "What follow-up was planned or carried out?", clean_value(d.get("follow up"))), ("Follow-up", "What was the patient's condition at discharge?", clean_value(d.get("discharge summary")))]
    return [(k, q, a) for k, q, a in out if len(set(tokens(a))) >= 2]


def questions(patients: dict[str, Patient]) -> list[Question]:
    out, seen = [], set()
    for p in patients.values():
        have = {x.id: set(tokens(x.text)) for x in p.passages}
        for kind, q, a in raw_pairs(p.reference):
            rel = tuple(i for i, t in have.items() if covered(a, t))
            if rel and (p.id, q) not in seen:
                seen.add((p.id, q))
                out.append(Question(p.id, kind, q, a, rel))
    return out


def reference_facts(ref: dict) -> list[str]:
    """The facts a good summary should mention: symptoms, findings, diagnoses, treatments."""
    out = [clean_value(ref.get("visit motivation"))]
    for key, fields in {"symptoms": ["name of symptom"], "medical examinations": ["result"], "diagnosis tests": ["result", "condition"], "surgeries": ["Type"], "treatments": ["name"]}.items():
        for x in _items(ref, key):
            out += [clean_value(x.get(f)) for f in fields]
    return list(dict.fromkeys(f for f in out if tokens(f)))


def reference_statements(ref: dict) -> list[str]:
    """The reference facts as short sentences. GPT-4 worded them, so they rarely match the note word for word."""
    out = []
    for s in _items(ref, "symptoms"):
        n, loc, t = clean_value(s.get("name of symptom")), clean_value(s.get("location")), clean_value(s.get("time"))
        if n:
            out.append(f"The patient had {n.lower()}" + (f" in the {loc.lower()}" if loc else "") + (f", {t.lower()}" if t else "") + ".")
    for key, name, verb, field in (
        ("medical examinations", "name", "showed", "result"), ("diagnosis tests", "test", "showed", "result"),
        ("surgeries", "Type", "was performed for", "reason"), ("treatments", "name", "was given for", "reason for taking"),
    ):
        for x in _items(ref, key):
            a, b = clean_value(x.get(name)), clean_value(x.get(field))
            if a and b:
                out.append(f"{a} {verb} {b}.")
    return [s for s in dict.fromkeys(out) if len(set(tokens(s))) >= 4]
