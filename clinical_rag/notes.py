"""Load the patient records and cut them into short passages that can be cited.

The records come from the open "Augmented Clinical Notes" dataset (EPFL). Each has
a clinical note from a published case report, and a conversation that was written
by a language model from that note. The dataset's own structured summary is kept
apart: it is used only to score the results, never as a source.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

from clinical_rag.config import SETTINGS
from clinical_rag.text import numbers, sentences, tokens

PASSAGE_CHARS = 380
EMPTY = {"", "none", "n/a", "na", "unknown", "not mentioned", "not specified", "not applicable", "null"}


@dataclass(frozen=True)
class Passage:
    id: str  # N1, N2 ... for the note, C1, C2 ... for the conversation
    text: str
    start: int
    end: int


@dataclass
class Patient:
    id: str
    note: str
    conversation: str
    passages: list[Passage]
    reference: dict = field(default_factory=dict)

    def passage(self, pid: str) -> Passage | None:
        return next((p for p in self.passages if p.id == pid), None)

    @cached_property
    def words(self) -> frozenset[str]:
        """Every word of the record, for checking that a name occurs in it at all."""
        return frozenset(tokens(self.note + " " + self.conversation))

    @property
    def label(self) -> dict:
        """Age, sex and reason for the visit, for the patient list."""
        info = self.reference.get("patient information") or {}
        reason = clean_value(self.reference.get("visit motivation")) or self.note[: sentences(self.note)[0][1]]
        return {"id": self.id, "age": tidy_age(clean_value(info.get("age"))), "sex": clean_value(info.get("sex")).lower(), "reason": reason}

    def to_dict(self) -> dict:
        return {**self.label, "note": self.note, "conversation": self.conversation, "passages": [asdict(p) for p in self.passages]}


def clean_value(v) -> str:
    s = "" if v is None else str(v).strip()
    return "" if s.lower().rstrip(".") in EMPTY else s


def tidy_age(age: str) -> str:
    """'Sixteen years old', '16-year-old' and '16' all become '16 years'."""
    n = sorted(numbers(age), key=float)
    if not n:
        return age
    unit = next((u for u in ("day", "week", "month") if u in age.lower() and "year" not in age.lower()), "year")
    return f"{n[-1]} {unit}{'' if n[-1] == '1' else 's'}"


def clean_note(text: str) -> str:
    """Fix literal '\\n' marks and the empty brackets left where figures were removed."""
    text = text.replace("\\n", "\n").replace("\\t", " ")
    text = re.sub(r"\s*[(\[](?:\s*(?:,|;|and|to|-|–)?\s*)*[)\]]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([.,;:])", r"\1", text)
    text = re.sub(r"^A a\b", "A", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def parse_reference(raw: str) -> dict:
    """The dataset's summaries are nearly JSON: some have raw line breaks or doubled quotes."""
    for text in (raw, re.sub(r'""None"+', '"None"', raw), re.sub(r'(?<=: )"+(.*?)"*(?=,?\n)', lambda m: json.dumps(m[1].replace('"', "'")), raw)):
        try:
            return json.loads(text, strict=False)
        except json.JSONDecodeError:
            continue
    out: dict = {}  # Last resort: collect whatever "key": "value" pairs can be read.
    for k, v in re.findall(r'"([^"\n]+)":\s*"+([^"\n]+)"', raw):
        out.setdefault("other", []).append({k: v})
        if k in ("visit motivation",):
            out[k] = v
        if k in ("age", "sex"):
            out.setdefault("patient information", {})[k] = v
    return out


def note_passages(note: str) -> list[Passage]:
    """Whole sentences, joined until they reach about 380 characters."""
    groups: list[list[int]] = []
    for a, b in sentences(note):
        if groups and b - groups[-1][0] <= PASSAGE_CHARS and "\n" not in note[groups[-1][1]:a]:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    return [Passage(f"N{i}", note[a:b].strip(), a, b) for i, (a, b) in enumerate(groups, 1)]


def conversation_passages(text: str) -> list[Passage]:
    """A question together with its reply, because a bare 'Yes' means nothing alone."""
    turns = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text) if m.group().strip()]
    out: list[list[int]] = []
    for a, b in turns:
        reply = not text[a:b].lstrip().lower().startswith("doctor")
        if out and reply and b - out[-1][0] <= 2 * PASSAGE_CHARS:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [Passage(f"C{i}", text[a:b].strip(), a, b) for i, (a, b) in enumerate(out, 1)]


def make_patient(row: dict) -> Patient:
    note = clean_note(row.get("full_note") or row.get("note") or "")
    talk = re.sub(r"\n\s*\n+", "\n", (row.get("conversation") or "").replace("\\n", "\n")).strip()
    return Patient(str(row["idx"]), note, talk, note_passages(note) + conversation_passages(talk), parse_reference(row.get("summary_json") or "{}"))


@lru_cache(maxsize=2)
def load_patients(path: Path = SETTINGS.notes) -> dict[str, Patient]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {p.id: p for p in map(make_patient, rows)}
