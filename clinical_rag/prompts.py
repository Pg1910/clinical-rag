"""What the language model is asked to do."""
from __future__ import annotations

RULES = """Rules:
- Use only the numbered passages below. Do not add medical knowledge of your own.
- One fact per statement. Keep it under 25 words, in plain clinical English.
- Stay close to the wording of the passage. Copy numbers, doses, dates and left or right exactly.
- In "sources", give the id of the passage that contains the fact. Do not write the id in the sentence.
- If the passages say nothing about something, leave it out."""

SUMMARY = """You are summarising one patient's record for a clinician.

{rules}

Write these four lists:
- subjective: why the patient came in, symptoms, history (3 to 5 statements)
- objective: examination findings and test results (3 to 5 statements)
- assessment: the diagnosis given in the record (1 to 2 statements)
- plan: treatment given, outcome and follow-up (2 to 5 statements)

Passages:
{passages}
"""

ANSWER = """Answer a clinician's question from one patient's record.

{rules}
- If the passages do not mention what the question asks about, set "found" to false and leave "answer" empty. Never answer a different question instead.

Question: {question}

Passages:
{passages}
"""


def statements(ids: list[str], most: int, least: int = 0) -> dict:
    """JSON shape of a list of statements. A source can only be one of the ids that were shown."""
    return {
        "type": "array",
        "minItems": least,
        "maxItems": most,
        "items": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "sources": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string", "enum": ids}}},
            "required": ["text", "sources"],
        },
    }


def summary_schema(ids: list[str]) -> dict:
    # Without a minimum, a small model sometimes closes every list at once and returns an empty summary.
    parts = {"subjective": (3, 5), "objective": (3, 5), "assessment": (1, 2), "plan": (2, 5)}
    return {"type": "object", "properties": {k: statements(ids, most, least) for k, (least, most) in parts.items()}, "required": list(parts)}


def answer_schema(ids: list[str]) -> dict:
    return {"type": "object", "properties": {"found": {"type": "boolean"}, "answer": statements(ids, 4)}, "required": ["found", "answer"]}
