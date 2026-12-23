"""How good are the summaries and answers?  Needs Ollama with the model from the settings.

    python -m benchmarks.generation write    # writes everything, can be stopped and continued
    python -m benchmarks.generation recheck  # applies a changed check to what is already written
    python -m benchmarks.generation score    # marks it

"Supported by the record" is not marked by this project's own check, which would always
give itself full marks. A separate model trained to recognise whether one text follows
from another (nli-deberta-v3-small) reads each statement next to the record.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict

import numpy as np

from benchmarks.facts import covered, is_tuning, questions, raw_pairs, reference_facts, reference_statements
from benchmarks.retrieval import mean_ci
from clinical_rag import llm, pipeline, prompts
from clinical_rag.config import ROOT, SETTINGS
from clinical_rag.notes import Patient
from clinical_rag.retrieval import SECTIONS, get_retriever
from clinical_rag.text import sentences, tokens

RUNS = ROOT / "benchmarks" / "runs"
JUDGE = "cross-encoder/nli-deberta-v3-small"
RECORD_CHARACTERS = 9000  # About as much of a record as fits next to the answer in the model's 4,096 tokens.
ANSWERABLE, UNANSWERABLE = 120, 120
GENERIC = set(tokens("what did the show where was located when start why performed given how respond to dose of condition point outcome patient test tests examination physical results blood scan surgery treatment come came hospital clinical contrast patient past medical history follow-up planned carried condition discharge performed initial repeat"))


def alone_schema() -> dict:
    parts = {"subjective": 5, "objective": 5, "assessment": 2, "plan": 5}
    return {"type": "object", "properties": {k: {"type": "array", "maxItems": n, "items": {"type": "string"}} for k, n in parts.items()}, "required": list(parts)}


def alone(p: Patient) -> dict:
    """The same model and the same four lists, with neither search nor check."""
    prompt = ("Summarise this patient's record for a clinician. Write four lists of short statements, one fact each: subjective (3 to 5), "
              "objective (3 to 5), assessment (1 to 2) and plan (2 to 5).\n\nRecord:\n" + p.note[:RECORD_CHARACTERS])
    raw, t = llm.generate(prompt, alone_schema())
    return {"statements": [str(s).strip() for k in SECTIONS for s in raw.get(k) or [] if str(s).strip()], "seconds": t["seconds"]}


def cannot_answer(patients: dict[str, Patient], n: int, rng: random.Random) -> list[tuple[str, str]]:
    """Questions about something another patient had and this record never mentions."""
    test = [p for p in patients.values() if not is_tuning(p.id)]
    out = []
    while len(out) < n:
        p, other = rng.sample(test, 2)
        pairs = raw_pairs(other.reference)
        if not pairs:
            continue
        kind, q, _ = rng.choice(pairs)
        if kind in ("Reason for visit", "History", "Follow-up"):
            continue  # These can be asked about anyone.
        about = [t for t in tokens(q) if t not in GENERIC and len(t) > 3]
        if about and not set(about) & p.words and (p.id, q) not in out:
            out.append((p.id, q))
    return out


def saved(name: str, make) -> dict:
    f = RUNS / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    f.parent.mkdir(parents=True, exist_ok=True)
    value = make()
    f.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return value


def plan(r) -> tuple[list, list]:
    rng = random.Random(11)
    pool = [q for q in questions(r.patients) if not is_tuning(q.patient)]
    by = defaultdict(list)
    for q in pool:
        by[q.patient].append(q)
    can = []
    order = sorted(by)
    rng.shuffle(order)
    while len(can) < min(ANSWERABLE, len(pool)):
        for pid in order:
            if by[pid] and len(can) < ANSWERABLE:
                can.append(by[pid].pop(rng.randrange(len(by[pid]))))
    return can, cannot_answer(r.patients, UNANSWERABLE, rng)


def ours(make) -> dict:
    """Also keeps what the model wrote before the check, so the check can be repeated without the model."""
    log: dict = {}
    return {**make(log), "log": log}


def ready():
    """The search, warmed up, so loading it is not counted in the first patient's time."""
    r = get_retriever()
    r.search(next(iter(r.patients)), "warm up", 1)
    return r


def recheck() -> None:
    """Apply the current check to replies that are already written."""
    r = ready()
    can, cannot = plan(r)
    asked = {"can": [(q.patient, q.text) for q in can], "cannot": cannot}
    for f in sorted(RUNS.glob("*/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if "raw" not in d.get("log", {}):
            continue
        if f.parent.name == "ours":
            new = pipeline.report(r.patients[f.stem], r, log=d["log"])
        else:
            pid, q = asked[f.parent.name][int(f.stem)]
            assert q == d["question"]
            new = pipeline.answer(r.patients[pid], r, q, log=d["log"])
        f.write_text(json.dumps({**new, "log": d["log"]}, ensure_ascii=False), encoding="utf-8")


def write() -> None:
    r = ready()
    if not llm.status()["ready"]:
        sys.exit("The language model is not running: " + llm.status()["hint"])
    start = time.time()
    test = [p for p in r.patients.values() if not is_tuning(p.id)]
    for i, p in enumerate(test):
        rep = saved(f"ours/{p.id}", lambda: ours(lambda log: pipeline.report(p, r, log=log)))
        assert rep["written_by"] != "record"
        saved(f"alone/{p.id}", lambda: alone(p))
        if i % 10 == 9:
            print(f"summaries {i + 1}/{len(test)}  {time.time() - start:.0f}s", flush=True)
    can, cannot = plan(r)
    for i, q in enumerate(can):
        saved(f"can/{i}", lambda: ours(lambda log: pipeline.answer(r.patients[q.patient], r, q.text, log=log)))
    print(f"questions with an answer done  {time.time() - start:.0f}s", flush=True)
    for i, (pid, q) in enumerate(cannot):
        saved(f"cannot/{i}", lambda: ours(lambda log: pipeline.answer(r.patients[pid], r, q, log=log)))
    print(f"all written  {time.time() - start:.0f}s", flush=True)


class Judge:
    """Does the record support this statement?"""

    def __init__(self, r):
        import torch
        from sentence_transformers import CrossEncoder

        self.r = r
        self.model = CrossEncoder(JUDGE, max_length=512, device="cuda" if torch.cuda.is_available() else "cpu")
        self.yes = next(i for i, name in self.model.model.config.id2label.items() if name.lower().startswith("entail"))

    def entailed(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        logits = np.asarray(self.model.predict(pairs, batch_size=32, show_progress_bar=False))
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, self.yes]

    def __call__(self, p: Patient, statements: list[str]) -> list[bool]:
        if not statements:
            return []
        a, b = self.r.range[p.id]
        near = self.r.embed(statements) @ self.r.faiss.reconstruct_n(a, b - a).T
        words = [set(tokens(x.text)) for x in p.passages]
        single = [" ".join(x.text[i:j].split()) for x in p.passages for i, j in sentences(x.text)]
        single_near = self.r.embed(statements) @ self.r.embed(single).T
        single_words = [set(tokens(x)) for x in single]
        pairs, owner = [], []
        for i, s in enumerate(statements):
            want = set(tokens(s))
            share = np.array([len(want & w) / max(len(want), 1) for w in words])
            top = [p.passages[j].text for j in np.argsort(-(share + near[i]))[:4]]
            # Single sentences too: the judge often misses a sentence inside a long passage, even when it is quoted word for word.
            alike = np.array([len(want & w) / max(len(want), 1) for w in single_words]) + single_near[i]
            for premise in top + [" ".join(top[:2]), " ".join(top[:3])] + [single[j] for j in np.argsort(-alike)[:3]]:
                pairs.append((premise, s))
                owner.append(i)
        prob = self.entailed(pairs)
        best = np.zeros(len(statements))
        np.maximum.at(best, owner, prob)
        return [bool(x) for x in best > 0.5]


def score() -> None:
    from rouge_score import rouge_scorer

    r = get_retriever()
    judge = Judge(r)
    rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    rng = random.Random(5)
    rows, who = defaultdict(list), []
    count = defaultdict(int)
    seconds, judged_true, judged_other = [], [], []
    test = [p for p in r.patients.values() if not is_tuning(p.id) and (RUNS / f"alone/{p.id}.json").exists()]
    for p in test:
        ours = json.loads((RUNS / f"ours/{p.id}.json").read_text(encoding="utf-8"))
        kept = [s["text"] for sec in ours["sections"] for s in sec["statements"]]
        texts = {
            "alone": json.loads((RUNS / f"alone/{p.id}.json").read_text(encoding="utf-8"))["statements"],
            "quoted": [s["text"] for sec in pipeline.report(p, r, use_model=False)["sections"] for s in sec["statements"]],
            "unchecked": kept + [x["text"] for x in ours["removed"]],
            "ours": kept,
        }
        facts, ref = reference_facts(p.reference), reference_statements(p.reference)
        ref_vectors = r.embed(ref) if ref else None
        who.append(p.id)
        for name, st in texts.items():
            whole = " ".join(st)
            have = set(tokens(whole))
            m = rouge.score(" ".join(ref), whole)
            rows[name].append({
                "supported": float(np.mean(judge(p, st))) if st else 0.0,
                "coverage": float(np.mean([covered(f, have) for f in facts])),
                "rouge1": m["rouge1"].fmeasure, "rougeL": m["rougeL"].fmeasure,
                "similarity": float((ref_vectors @ r.embed(st).T).max(1).mean()) if st and ref else 0.0,
                "statements": float(len(st)),
            })
        for k in ("written", "kept", "removed", "corrected"):
            count[k] += ours["counts"][k]
        seconds.append(ours["seconds"]["total"])
        judged_true += judge(p, ref)
        other = r.patients[rng.choice([x.id for x in test if x.id != p.id])]
        judged_other += judge(p, reference_statements(other.reference))
    out = {
        "patients": len(test), "model": SETTINGS.model, "judge": JUDGE, "methods": {k: mean_ci(v, who) for k, v in rows.items()},
        **count, "seconds": round(float(np.mean(seconds)), 1),
        "judge_check": {"reference_statements_accepted": round(float(np.mean(judged_true)), 4), "other_patients_accepted": round(float(np.mean(judged_other)), 4)},
    }
    (SETTINGS.results / "reports.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, m in out["methods"].items():
        print(f"{k:10}", "  ".join(f"{a} {v['mean']:.3f}" for a, v in m.items()))
    print(dict(count), out["seconds"], "s", out["judge_check"])

    can, cannot = plan(r)
    a = [json.loads((RUNS / f"can/{i}.json").read_text(encoding="utf-8")) for i in range(len(can))]
    b = [json.loads((RUNS / f"cannot/{i}.json").read_text(encoding="utf-8")) for i in range(len(cannot))]
    said = [" ".join(s["text"] for s in x["statements"]) for x in a]
    # Right if it has the words of the reference answer, or if the judge finds that the reference follows from it.
    follows = judge.entailed([(f"{q.text} {t}", f"{q.text} {q.answer}") for q, t in zip(can, said)]) > 0.5
    right = [bool(t) and (covered(q.answer, set(tokens(t + " " + q.text))) or bool(f)) for q, t, f in zip(can, said, follows)]
    close = [float(v @ w) for v, w in zip(r.embed([q.answer for q in can]), r.embed([t or "." for t in said]))]

    def rate(values, ids):
        return mean_ci([{"x": float(v)} for v in values], ids)["x"]

    out = {
        "answerable": {"tested": len(a), "answered": rate([x["found"] for x in a], [q.patient for q in can]), "correct": rate(right, [q.patient for q in can]), "similarity": round(float(np.mean(close)), 4)},
        "unanswerable": {"tested": len(b), "declined": rate([not x["found"] for x in b], [p for p, _ in cannot])},
        "seconds": round(float(np.mean([x["seconds"]["total"] for x in a + b])), 1),
    }
    (SETTINGS.results / "questions.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    {"write": write, "recheck": recheck, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
