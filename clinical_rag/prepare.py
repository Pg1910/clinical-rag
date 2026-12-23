"""Write the summary and a few answers for every patient in advance:  python -m clinical_rag.prepare

The app then opens each patient at once, and the exported copy has something to show.
Files that are already there are kept, so it can be stopped and continued.
"""
from __future__ import annotations

import json
import random
import sys
import time

from clinical_rag import llm, pipeline
from clinical_rag.config import SETTINGS
from clinical_rag.notes import Patient
from clinical_rag.retrieval import get_retriever


def example_questions(p: Patient) -> list[str]:
    """Three questions about this patient's own tests and treatment, and one the record leaves open."""
    from benchmarks.facts import covered, raw_pairs
    from clinical_rag.text import tokens

    have = [set(tokens(x.text)) for x in p.passages]
    pool: dict[str, list[str]] = {}
    for kind, q, a in raw_pairs(p.reference):
        if any(covered(a, h) for h in have) and len(q) < 90 and q not in pool.get(kind, []):
            pool.setdefault(kind, []).append(q)
    rng = random.Random(p.id)
    out = [rng.choice(pool[k]) for k in ("Tests", "Examination", "Treatment", "Surgery", "Follow-up", "Symptoms", "History") if k in pool][:3]
    if not any(w.startswith("allerg") for w in p.words):
        out.append("Does the patient have any drug allergies?")
    return out


def main() -> None:
    state = llm.status()
    if not state["ready"]:
        sys.exit("The language model is not running. " + state["hint"])
    r = get_retriever()
    answers = SETTINGS.reports.parent / "answers"
    answers.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for i, p in enumerate(r.patients.values(), 1):
        if pipeline.saved_report(p.id) is None:
            rep = pipeline.report(p, r)
            if rep["written_by"] == "record":
                sys.exit("The language model stopped answering. Start it again and run this once more.")
            pipeline.save_report(rep)
        f = answers / f"{p.id}.json"
        if not f.exists():
            f.write_text(json.dumps([pipeline.answer(p, r, q) for q in example_questions(p)], ensure_ascii=False, indent=1), encoding="utf-8")
        if i % 10 == 0:
            print(f"{i} patients, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
