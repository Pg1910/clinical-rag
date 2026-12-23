"""From a patient's record to a checked summary, or to a checked answer."""
from __future__ import annotations

import json
import time
from dataclasses import asdict

import numpy as np

from clinical_rag import llm, prompts
from clinical_rag.config import SETTINGS
from clinical_rag.notes import Passage, Patient
from clinical_rag.retrieval import SECTIONS, Hit, Retriever
from clinical_rag.text import sentences, tokens
from clinical_rag.verify import check_all

ANSWER_PASSAGES = 6
GATE = 0.62  # If no sentence comes this close in meaning to the question, the record does not answer it. Chosen on the tuning patients.
MIN_SIMILARITY = 0.65  # Below this, a sentence is not treated as an answer when no model is running. Chosen on the tuning patients.

# Questions about these words only are about something every record covers, so the gate does not apply to them.
_GENERAL = frozenset(tokens(
    "come came visit admitted admission presented complain complaint symptoms problem reason reported brought wrong main chief past medical history previous illness suffer "
    "physical clinical examination exam findings found signs diagnosis diagnosed final disease "
    "treatment treated therapy outcome discharge discharged condition follow followed up planned plan recover recovery end happened"
))
_FILLER = frozenset(tokens("hospital clinic doctor patient show showed reveal given give received get carried out case person man woman tell describe summary summarise"))


def _show(passages: list[Passage]) -> str:
    return "\n".join(f"[{p.id}] {' '.join(p.text.split())}" for p in passages)


def _merge(lists: list[list[Hit]], patient: Patient) -> list[Passage]:
    ids = {h.passage.id for hits in lists for h in hits}
    return [p for p in patient.passages if p.id in ids]


def report(patient: Patient, retriever: Retriever, use_model: bool = True, log: dict | None = None) -> dict:
    """Search per section, write, then check. Falls back to quoting the record without a model.

    The model's unchecked reply is put into `log`. A reply that is already there is checked again instead of asking the model.
    """
    log = {} if log is None else log
    start = time.perf_counter()
    found = {name: retriever.for_section(patient.id, name) for name in SECTIONS}
    search_seconds = time.perf_counter() - start
    timing, by = {"search": round(search_seconds, 3)}, "record"
    raw: dict = {}
    if use_model:
        try:
            shown = _merge(list(found.values()), patient)
            ids = [p.id for p in shown]
            text = _show(shown)
            if "raw" not in log:
                log["raw"], spent = llm.generate(prompts.SUMMARY.format(rules=prompts.RULES, passages=text), prompts.summary_schema(ids))
                log["seconds"] = spent["seconds"]
            raw, timing["model"] = log["raw"], log["seconds"]
            by = "model"
        except llm.ModelUnavailable:
            raw = {}

    begin = time.perf_counter()
    sections, removed, written, corrected = [], [], 0, 0
    for name, spec in SECTIONS.items():
        if by == "model":
            items = raw.get(name) or []
            c = check_all(items, patient)
            kept = c.kept
            written += len(kept) + len(c.removed)
            removed += [{**r, "section": spec["title"]} for r in c.removed]
            corrected += sum(s.corrected for s in kept)
        else:
            kept = quote(patient, retriever, name, found[name])
        sections.append({"key": name, "title": spec["title"], "statements": [asdict(s) if by == "model" else s for s in kept]})
    timing["check"] = round(time.perf_counter() - begin, 3)
    timing["total"] = round(timing["search"] + timing.get("model", 0) + timing["check"], 2)
    return {
        "patient": patient.id,
        "written_by": SETTINGS.model if by == "model" else "record",
        "sections": sections,
        "removed": removed,
        "counts": {"written": written, "kept": sum(len(s["statements"]) for s in sections), "removed": len(removed), "corrected": corrected},
        "seconds": timing,
    }


def quote(patient: Patient, retriever: Retriever, section: str, hits: list[Hit], most: int = 3) -> list[dict]:
    """Without a model: the sentences of the record that best fit this section, word for word."""
    questions = retriever.embed(SECTIONS[section]["questions"], question=True)
    cands = [(h.passage, " ".join(h.passage.text[a:b].split())) for h in hits if h.passage.id[0] == "N" for a, b in sentences(h.passage.text)]
    cands = [(p, s) for p, s in cands if len(tokens(s)) >= 4]
    if not cands:
        return []
    fit = (retriever.embed([s for _, s in cands]) @ questions.T).max(1)
    cues = SECTIONS[section]["cues"]
    fit = fit + np.array([0.05 * min(sum(c in s.lower() for c in cues), 4) for _, s in cands])
    order = sorted(np.argsort(-fit)[:most])
    return [{"text": cands[i][1], "sources": [cands[i][0].id], "corrected": False} for i in order]


def is_general(question: str) -> bool:
    """True for a question that can be asked about anyone, such as "Why did the patient come in?"."""
    words = set(tokens(question))
    return bool(words & _GENERAL) and words <= _GENERAL | _FILLER


def answer(patient: Patient, retriever: Retriever, question: str, use_model: bool = True, log: dict | None = None) -> dict:
    """Answer one question, with sources, or say that the record does not contain it. For `log`, see `report`."""
    log = {} if log is None else log
    start = time.perf_counter()
    general = is_general(question)
    hits = retriever.search(patient.id, question, ANSWER_PASSAGES)
    search_seconds = time.perf_counter() - start
    near = _sentences_near(retriever, question, hits)
    removed: list[dict] = []
    by, kept = "record", []
    if use_model and not general and max((x[2] for x in near), default=0) < GATE:
        by = "gate"
    elif use_model:
        try:
            shown = [h.passage for h in hits]
            if "raw" not in log:
                log["raw"], spent = llm.generate(prompts.ANSWER.format(rules=prompts.RULES, question=question, passages=_show(shown)), prompts.answer_schema([p.id for p in shown]), 350)
                log["seconds"] = spent["seconds"]
            raw = log["raw"]
            by = SETTINGS.model
            if raw.get("found"):
                c = check_all(raw.get("answer") or [], patient)
                kept, removed = [asdict(s) for s in c.kept], c.removed
        except llm.ModelUnavailable:
            pass
    if by == "record":
        best = sorted((x for x in near if general or x[2] >= MIN_SIMILARITY), key=lambda x: -x[2])[:2]
        kept = [{"text": text, "sources": [pid], "corrected": False} for pid, text, _ in best]
    return {
        "patient": patient.id, "question": question, "written_by": by, "found": bool(kept), "statements": kept, "removed": removed,
        "closest": [h.passage.id for h in hits[:3]],
        "seconds": {"search": round(search_seconds, 3), "total": round(search_seconds + log.get("seconds", 0), 2)},
    }


def _sentences_near(retriever: Retriever, question: str, hits: list[Hit]) -> list[tuple[str, str, float]]:
    """Sentences of the best passages, and how close each one is in meaning to the question."""
    cands = [(h.passage.id, " ".join(h.passage.text[a:b].split())) for h in hits[:4] for a, b in sentences(h.passage.text)]
    cands = [(i, s) for i, s in cands if len(tokens(s)) >= 3 and not s.lower().startswith("doctor:")]
    if not cands:
        return []
    near = (retriever.embed([s for _, s in cands]) @ retriever.embed([question], question=True).T)[:, 0]
    return [(i, s, float(x)) for (i, s), x in zip(cands, near)]


def saved_report(patient_id: str) -> dict | None:
    f = SETTINGS.reports / f"{patient_id}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def save_report(r: dict) -> None:
    SETTINGS.reports.mkdir(parents=True, exist_ok=True)
    (SETTINGS.reports / f"{r['patient']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
