"""Does the check remove wrong statements and keep true ones?  No language model needed.

    python -m benchmarks.checker

True statements are the reference facts written by GPT-4. Each mistake is planted in a
statement that the check accepts, so a removal is caused by the mistake alone.
"""
from __future__ import annotations

import json
import random
import re
import sys

import numpy as np

from benchmarks.facts import is_tuning, reference_statements
from clinical_rag.config import SETTINGS
from clinical_rag.notes import load_patients
from clinical_rag.text import numbers, tokens
from clinical_rag.verify import check


def wrong_number(s: str, rng: random.Random, patient, names) -> str | None:
    found = list(re.finditer(r"\d+(?:\.\d+)?", s))
    if not found:
        return None
    m = rng.choice(found)
    old = m.group()
    for _ in range(20):
        new = f"{float(old) * rng.choice([0.5, 0.8, 1.3, 2, 10]):.1f}" if "." in old else str(max(1, int(old) + rng.choice([-7, -3, -2, 2, 3, 5, 10, 20])))
        out = s[: m.start()] + new + s[m.end():]
        if numbers(out) != numbers(s):
            return out
    return None


def wrong_side(s: str, rng, patient, names) -> str | None:
    swap = {"left": "right", "right": "left", "Left": "Right", "Right": "Left"}
    out = re.sub(r"\b(left|right)\b", lambda m: swap.get(m.group(), swap[m.group().lower()]), s, flags=re.I)
    return out if out != s else None


def wrong_direction(s: str, rng, patient, names) -> str | None:
    swap = {a: b for x, y in (("medial", "lateral"), ("upper", "lower"), ("proximal", "distal"), ("anterior", "posterior"), ("superior", "inferior")) for a, b in ((x, y), (y, x))}
    out = re.sub(rf"\b({'|'.join(swap)})\b", lambda m: swap[m.group().lower()], s, flags=re.I)
    return out if out != s else None


def opposite(s: str, rng, patient, names) -> str | None:
    for a, b in ((r"\bThe patient had (?!no\b)", "The patient had no "), (r"\bshowed (?!no\b|normal\b|negative\b|not\b|absen)", "showed no "), (r"\bshowed no ", "showed "), (r"\bThe patient had no ", "The patient had ")):
        if re.search(a, s) and not re.search(r"(?i)\b(?:had|showed) (?:no|not|normal|negative|did not|absen\w*|inconclusive|unremarkable)\b", s) or "showed no" in a and re.search(a, s):
            return re.sub(a, b, s, count=1)
    return None


def wrong_name(s: str, rng, patient, names) -> str | None:
    """Swap a drug or a finding for one from another patient that this record never mentions."""
    have = set(tokens(patient.note + " " + patient.conversation))
    here = [n for n in names[patient.id] if n.lower() in s.lower()]
    if not here:
        return None
    old = max(here, key=len)
    for _ in range(40):
        new = rng.choice(names[rng.choice(list(names))] or [""])
        if new and not set(tokens(new)) & have and abs(len(new.split()) - len(old.split())) <= 1:
            return re.sub(re.escape(old), new, s, count=1, flags=re.I)
    return None


KINDS = {"A wrong number, dose or date": wrong_number, "Left and right swapped": wrong_side, "Upper and lower, or another pair, swapped": wrong_direction, "Yes turned into no, or no into yes": opposite, "A drug or finding the patient never had": wrong_name}


def run(part: str) -> tuple[list[dict], list[tuple]]:
    patients = load_patients()
    picked = {k: p for k, p in patients.items() if is_tuning(k) == (part == "tuning")}
    names = {}
    for p in patients.values():
        found = []
        for key, f in (("treatments", "name"), ("symptoms", "name of symptom"), ("diagnosis tests", "condition")):
            v = p.reference.get(key)
            for x in v if isinstance(v, list) else [v] if isinstance(v, dict) else []:
                n = str(x.get(f) or "") if isinstance(x, dict) else ""
                if n and n.lower() not in ("none", "n/a") and len(n.split()) <= 4:
                    found.append(n)
        names[p.id] = sorted(set(found))
    rng = random.Random(7)
    true = [(p, s) for p in picked.values() for s in reference_statements(p.reference)]
    kept = [(p, s) for p, s in true if check(s, [], p)[0]]
    rows, missed = [], []
    for name, plant in KINDS.items():
        done = []
        for p, s in kept:
            bad = plant(s, rng, p, names)
            if bad and bad != s:
                removed = check(bad, [], p)[0] is None
                done.append(removed)
                if not removed:
                    missed.append((name, s, bad))
        rows.append({"name": name, "removed": round(float(np.mean(done)), 4), "tested": len(done)})
    others = [s for _, s in kept]
    done = []
    for p, _ in kept:
        s = rng.choice(others)
        if s not in reference_statements(p.reference):
            done.append(check(s, [], p)[0] is None)
    rows.append({"name": "A statement about another patient", "removed": round(float(np.mean(done)), 4), "tested": len(done)})
    rows.append({"name": "No mistake: true statement removed by error", "removed": round(1 - len(kept) / len(true), 4), "tested": len(true), "correct": True})
    return rows, missed


if __name__ == "__main__":
    part = "tuning" if "--tuning" in sys.argv else "test"
    rows, missed = run(part)
    for r in rows:
        print(f"{r['name']:48} removed {100 * r['removed']:5.1f}%  of {r['tested']}")
    if part == "tuning":
        random.Random(1).shuffle(missed)
        for m in missed[:14]:
            print("missed", m)
    else:
        SETTINGS.results.mkdir(parents=True, exist_ok=True)
        (SETTINGS.results / "checker.json").write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
