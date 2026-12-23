"""How often does the search find the passage that holds the answer?

    python -m benchmarks.retrieval
"""
from __future__ import annotations

import itertools
import json
import time
from collections import defaultdict

import numpy as np

from benchmarks.facts import is_tuning, questions
from clinical_rag.config import SETTINGS
from clinical_rag.retrieval import MEANING, NOTE, RANK_OFFSET, fuse, get_retriever
from clinical_rag.text import tokens

K = 5


def measure(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    gains = [1.0 if i in relevant else 0.0 for i in ranked[:10]]
    ideal = sum(1 / np.log2(i + 2) for i in range(min(len(relevant), 10)))
    first = next((i for i, g in enumerate(gains) if g), None)
    return {
        "hit": float(any(gains[:K])),
        "recall": sum(gains[:K]) / min(len(relevant), K),
        "mrr": 1 / (first + 1) if first is not None else 0.0,
        "ndcg": sum(g / np.log2(i + 2) for i, g in enumerate(gains)) / ideal,
    }


def mean_ci(rows: list[dict], patients: list[str]) -> dict:
    """Mean with a 95% interval, resampling whole patients."""
    keys = list(rows[0])
    x = np.array([[r[k] for k in keys] for r in rows])
    ids = np.unique(patients, return_inverse=True)[1]
    members = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    rng = np.random.default_rng(0)
    boots = [x[np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])].mean(0) for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {k: {"mean": round(float(x[:, i].mean()), 4), "low": round(float(lo[i]), 4), "high": round(float(hi[i]), 4)} for i, k in enumerate(keys)}


def main() -> None:
    r = get_retriever()
    qs = questions(r.patients)
    tune, test = [q for q in qs if is_tuning(q.patient)], [q for q in qs if not is_tuning(q.patient)]
    print(len(qs), "questions,", len(tune), "for tuning,", len(test), "for the scores")

    vectors = r.embed([q.text for q in qs], question=True)
    scores = {q: r.scores(q.patient, q.text, vectors[i : i + 1]) for i, q in enumerate(qs)}
    note = {p.id: np.array([x.id[0] == "N" for x in p.passages]) for p in r.patients.values()}

    def ids(q, s: np.ndarray) -> list[str]:
        return [r.patients[q.patient].passages[i].id for i in np.argsort(-s, kind="stable")]

    def combined(q, *setting) -> list[str]:
        return ids(q, fuse(*scores[q], note[q.patient], *setting))

    grid = {g: float(np.mean([measure(combined(q, *g), set(q.relevant))["ndcg"] for q in tune])) for g in itertools.product((5, 10, 20), (0.6, 1.0, 1.5), (0.0, 0.1, 0.2, 0.3))}
    best = max(grid, key=grid.get)
    print("best on the tuning patients: offset, weight, note =", best, round(grid[best], 3), "| in use:", (RANK_OFFSET, MEANING, NOTE), round(grid[RANK_OFFSET, MEANING, NOTE], 3))

    # The first version of this project searched every patient's record at once, took the top 30
    # and only then dropped the passages that belonged to other people. The same rule is applied
    # here to the same passages, so the rows differ only in how the search is done.
    owner = np.concatenate([[p] * (b - a) for p, (a, b) in r.range.items()])
    at = {q: i for i, q in enumerate(qs)}
    sims = vectors[[at[q] for q in test]] @ r.faiss.reconstruct_n(0, r.faiss.ntotal).T

    def search_all_then_filter(j: int, q) -> list[str]:
        words = np.asarray(r.bm25.get_scores(tokens(q.text)), np.float32)
        near = np.argsort(-sims[j])[:150]
        near_scores = np.zeros_like(words)
        near_scores[near] = (sims[j][near] - sims[j][near].min()) / (np.ptp(sims[j][near]) + 1e-9)
        top = np.argsort(-(0.55 * words / (words.max() + 1e-9) + 0.45 * near_scores))[:30]
        return [r.flat[i].id for i in top if owner[i] == q.patient]

    methods = {
        "first_version": [search_all_then_filter(j, q) for j, q in enumerate(test)],
        "words": [ids(q, scores[q][0]) for q in test],
        "meaning": [ids(q, scores[q][1]) for q in test],
        "combined": [combined(q) for q in test],
    }
    who = [q.patient for q in test]
    table = {name: mean_ci([measure(x, set(q.relevant)) for x, q in zip(ranked, test)], who) for name, ranked in methods.items()}
    table["first_version"]["nothing_found"] = round(float(np.mean([not x for x in methods["first_version"]])), 4)

    by_kind = defaultdict(list)
    for x, q in zip(methods["combined"], test):
        by_kind[q.kind].append(measure(x, set(q.relevant))["hit"])

    start = time.perf_counter()
    for q in test[:60]:
        r.search(q.patient, q.text, K)
    out = {
        "questions": len(test), "patients": len(set(who)), "tuning_questions": len(tune), "passages": len(r.flat), "k": K,
        "embedding_model": SETTINGS.embed_model, "settings": {"offset": RANK_OFFSET, "meaning": MEANING, "note": NOTE}, "methods": table,
        "by_kind": {k: {"hit": round(float(np.mean(v)), 4), "questions": len(v)} for k, v in sorted(by_kind.items(), key=lambda t: -np.mean(t[1]))},
        "ms_per_search": round((time.perf_counter() - start) / 60 * 1000, 1),
    }
    SETTINGS.results.mkdir(parents=True, exist_ok=True)
    (SETTINGS.results / "retrieval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, m in table.items():
        print(f"{name:14}", "  ".join(f"{k} {v['mean']:.3f}" if isinstance(v, dict) else f"{k} {v}" for k, v in m.items()))
    print(out["by_kind"], out["ms_per_search"], "ms")


if __name__ == "__main__":
    main()
