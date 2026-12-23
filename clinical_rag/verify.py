"""Check every statement against the passages it cites, without using a model.

A statement is kept only if its cited passages
  1. have every number it mentions, next to one of the same words,
  2. have at least 60% of its meaningful words,
  3. name the same side of the body for the same thing (left or right, medial or lateral, upper or lower),
  4. and say the same yes or no ("no fever" is not "fever").
It is also removed if it uses an uncommon word, such as the name of a drug or a
disease, that appears nowhere in this patient's record.

If the cited passages fail but another passage of the same patient passes, the
citation is corrected. Otherwise the statement is removed, and the reason is kept.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from clinical_rag.notes import Passage, Patient, load_patients
from clinical_rag.text import sentences, stem, tokens

MIN_WORDS = 0.6
MAX_NEW = 0.25  # Largest share of words that may be missing from the whole record.
COMMON = 16  # A word found in the records of at least this many of the 80 patients counts as common.
_NEGATION = re.compile(r"\b(?:no|not|without|never|none|nor|neither|denie[sd]|deny|absent|absence|negative|unremarkable|ruled out|free of|cannot|unable|inability|failed|\w+n['’]t)\b", re.I)
_CLAUSE = re.compile(r"[;:]|,(?!\d)| but | however | although | which | and (?=(?:has|had|was|were|is|did|does|she|he|they|the)\b)", re.I)
_BOTH = re.compile(r"\b(?:both|bilateral(?:ly)?)\b", re.I)
_IDS = r"[NC]\d+(?:\s*(?:,|and|-)\s*[NC]\d+)*"
# A source written into the sentence itself: "Source: N3", "[N3]", "{N3}", "(N3)" or ". 3" after the full stop.
_SOURCE_NOTE = re.compile(rf"\s*(?:[\[({{]\s*sources?\s*:?\s*{_IDS}\s*[\])}}]|[\[{{]\s*{_IDS}\s*[\]}}]|\bsources?\s*:?\s*{_IDS})", re.I)
_BRACKETS = re.compile(rf"\s*\(\s*({_IDS})\s*\)")
_LOOSE_NUMBER = re.compile(r"(\w+)([.!?])\s+(\d{1,2}(?:\s*,\s*\d{1,2})*)\.?$")
# "... for 14 years. N1." and also "... 3C, 3N." or an empty "Source:"
_ID_AFTER_END = re.compile(r"(\w+)([.!?])\s+((?:[NC]\d+|\d+[NC])(?:\s*(?:,|;|and|-)\s*(?:[NC]\d+|\d+[NC]))*|[Ss]ources?\s*:?)\W*$")
_ID_AT_END = re.compile(r"(\S+)\s+([NC]\d+)\W*$")
_SHORT_FORMS = {"temp", "approx", "no", "nos", "vs", "fig", "dr", "ca", "gr", "st", "wt", "max", "min", "avg"}
_SIDES = {"left", "right", "bilateral"}
_PAIRS = (("medial", "lateral"), ("upper", "lower"), ("proximal", "distal"), ("anterior", "posterior"), ("superior", "inferior"))
_OPPOSITE = {a: b for x, y in _PAIRS for a, b in ((x, y), (y, x))}
REASONS = {
    "words": "The record does not say this in the passages it cites.",
    "number": "A number in this statement is not in the record it cites.",
    "side": "The side of the body does not match the record.",
    "negation": "The record says the opposite, or does not rule this out.",
    "name": "This names something that is nowhere in the patient's record.",
    "uncited": "No source was given.",
}


@dataclass
class Statement:
    text: str
    sources: list[str] = field(default_factory=list)
    corrected: bool = False  # The model cited the wrong passage and the right one was found.


@dataclass
class Checked:
    kept: list[Statement]
    removed: list[dict]


def _clauses(sentence: str) -> list[tuple[str, bool]]:
    """Parts of a sentence, and whether each one continues a list such as 'no fever, chills or cough'."""
    parts = [c for c in _CLAUSE.split(sentence) if c and c.strip()]
    out, listing = [], False
    for i, c in enumerate(parts):
        rest = " ".join(parts[i:])
        listing = listing and len(tokens(c)) <= 3 and bool(re.search(r"\b(?:or|nor)\b", rest))
        out.append((c, listing))
        listing = listing or bool(_NEGATION.search(c))
    return out


@lru_cache(maxsize=20000)
def _marked(text: str) -> tuple[tuple[str, bool], ...]:
    """Every word of the text in order, and whether it is negated."""
    text = _BOTH.sub("bilateral", " ".join(text.split()))
    out: list[tuple[str, bool]] = []
    for a, b in sentences(text) or [(0, len(text))]:
        for clause, listing in _clauses(text[a:b]):
            m = _NEGATION.search(clause)
            if m is None:
                out += [(t, listing) for t in tokens(clause)]
                continue
            before, word, after = tokens(clause[: m.start()]), tokens(m.group()), tokens(clause[m.end():])
            # "Fever was absent" negates what comes before, "no fever" what comes after.
            out += [(t, not after) for t in before] + [(t, True) for t in word] + [(t, i < 8) for i, t in enumerate(after)]
        out.append((".", False))  # Keeps words of two sentences from counting as neighbours.
        out += [(".", False)] * 3
    return tuple(out)


def _is_number(t: str) -> bool:
    return t[0].isdigit()


def _value(t: str) -> str:
    try:
        return f"{float(t):g}"
    except ValueError:
        return t


def _near(words: list[str], i: int, reach: int) -> set[str]:
    return {w for w in words[max(0, i - reach): i] + words[i + 1: i + 1 + reach] if w != "." and not _is_number(w) and w not in _SIDES}


def _wrong_number(said: list[str], source: list[str]) -> bool:
    for i, w in enumerate(said):
        if not _is_number(w):
            continue
        places = [j for j, v in enumerate(source) if _is_number(v) and _value(v) == _value(w)]
        if not places:
            return True
        near = _near(said, i, 2) & set(source)
        if near and not any(near & _near(source, j, 5) for j in places):
            return True
    return False


def _wrong_side(said: list[str], source: list[str]) -> bool:
    for i, w in enumerate(said):
        if w not in _SIDES:
            continue
        if not {w, "bilateral"} & set(source) and not (w == "bilateral" and {"left", "right"} <= set(source)):
            return True
        named = [v for v in said[i + 1: i + 4] if v in source and v != "." and not _is_number(v) and v not in _SIDES]
        named = named or [v for v in said[max(0, i - 2): i] if v in source and v != "." and not _is_number(v)]
        if not named or w == "bilateral":
            continue
        thing = named[0]
        around = [set(source[max(0, j - 4): j + 4]) & _SIDES for j, v in enumerate(source) if v == thing]
        if not any({w, "bilateral"} & s for s in around):
            return True
    return False


def _wrong_direction(said: list[str], source: list[str]) -> bool:
    """True if the source puts the same thing on the opposite side, such as "medial condyle" for "lateral condyle".

    A direction the source does not mention at all is fine: "lower limb" is a fair way to say "leg".
    """
    for i, w in enumerate(said):
        if w not in _OPPOSITE:
            continue
        named = [v for v in said[i + 1: i + 4] if v in source and v != "." and not _is_number(v) and v not in _SIDES and v not in _OPPOSITE]
        if not named:
            continue
        around = [set(source[max(0, j - 3): j]) for j, v in enumerate(source) if v == named[0]]
        if any(_OPPOSITE[w] in a for a in around) and not any(w in a for a in around):
            return True
    return False


def _opposite(said: tuple[tuple[str, bool], ...], source: tuple[tuple[str, bool], ...]) -> bool:
    """True if what the statement denies is only ever affirmed in the source, or the other way round."""
    seen: dict[str, set[bool]] = {}
    for w, no in source:
        seen.setdefault(w, set()).add(no)
    for no in (True, False):
        words = {w for w, n in said if n == no and w in seen and w not in _SIDES and w != "." and not _is_number(w) and not _NEGATION.fullmatch(w) and w not in _PLAIN}
        against = {w for w in words if seen[w] == {not no}}
        if words and len(against) >= (0.5 if no else 0.6) * len(words):
            return True
    return False


# Words that say how something was found, not what was found.
_PLAIN = frozenset(stem(w) for w in "show showed reveal revealed demonstrate demonstrated find found finding findings evidence sign signs report reported note noted test tests result results examination history given performed normal".split())


@lru_cache(maxsize=1)
def _common_words() -> frozenset[str]:
    count = Counter(w for p in load_patients().values() for w in set(tokens(p.note + " " + p.conversation)))
    return frozenset(w for w, n in count.items() if n >= COMMON)


# Words for telling what happened. They name no drug, disease or finding, so they need not be in the record.
_ORDINARY = frozenset(t for w in """currently current approximately about around nearly almost roughly initially initial subsequently subsequent
later earlier previously previous recently recent eventually finally afterwards following followed prior before after during within since until
sustained experienced experiencing suffered suffering presented presenting presentation complained complaint complaints described noticed observed identified detected
revealed indicated confirmed confirming suggested demonstrated documented recorded noted reported stated felt denied
underwent undergone performed conducted carried received receiving administered prescribed started began begun initiated commenced continued discontinued stopped
completed scheduled planned recommended advised referred transferred admitted discharged discharge returned visited evaluated assessed examined investigated monitored managed treated
resolved improved improvement improving worsened worsening deteriorated progressed progressing progression persisted persistent recovered recovery healed developed developing
occurred occurring appeared arose led caused causing resulted resulting due associated related including included involving involved affecting affected
successful successfully uneventful uneventfully satisfactory good well normally gradually gradual rapidly suddenly slowly slightly significantly significant severe mild moderate
approximate multiple several various different additional further other another same similar overall general initially located situated measuring measured
patient patients preoperative preoperatively postoperative postoperatively intraoperative procedure procedures intervention treatment therapy condition conditions
injury injuries complication complications concern concerns concerned issue issues episode episodes duration period week weeks month months year years day days hour hours
treat treating manage managed stabilize stabilise reduce reduced reducing remove removed removal improve repair repaired retain prevent surgery surgical surgically assessment clinical physical lab labs laboratory result results
woman man female male girl boy child adult aged old visit follow-up""".split() for t in tokens(w))


def _initials(record: str) -> frozenset[str]:
    """Abbreviations the record spells out: 'white blood cell' allows 'WBC'."""
    words = re.findall(r"[A-Za-z]+", record.lower())
    return frozenset("".join(w[0] for w in words[i: i + n]) for n in (3, 4, 5) for i in range(len(words) - n + 1))


_ENDING = re.compile(r"(?:ful|fully|ness|ing|ed|e?s|al|ally|ly|y|ment|ation)$")  # Not "less": painless is not a form of pain.


def _same_word(w: str, words: frozenset[str], starts: set[str]) -> bool:
    """'painful' counts as 'pain', and 'abdomen' as 'abdominal'."""
    base = _ENDING.sub("", w)
    return w in words or (len(w) >= 5 and w[:5] in starts) or (len(base) >= 4 and base in words)


def _unknown_name(statement: str, patient: Patient) -> bool:
    """An uncommon word, or too many words of any kind, that the record never uses."""
    said = [w for w in tokens(statement) if not _is_number(w)]
    short = [t for m in re.findall(r"\b[A-Z]{3,5}\b", statement) if m.lower() in _initials(patient.note) for t in tokens(m)]
    starts = {w[:5] for w in patient.words if len(w) >= 5}
    new = [w for w in said if w not in _ORDINARY and w not in short and not _same_word(w, patient.words, starts)]
    return any(len(w) >= 3 and w not in _common_words() for w in new) or len(new) > MAX_NEW * len(said)


def problem(statement: str, passages: list[Passage]) -> str | None:
    """The first reason the passages do not support the statement, or None if they do."""
    if not passages:
        return "uncited"
    said = _marked(statement)
    source = tuple(x for p in passages for x in _marked(p.text))
    said_words, source_words = [w for w, _ in said], [w for w, _ in source]
    if _wrong_number(said_words, source_words):
        return "number"
    want = [t for t in said_words if t != "." and not _is_number(t)]
    have = set(source_words)
    if want and sum(t in have for t in want) / len(want) < MIN_WORDS:
        return "words"
    if _wrong_side(said_words, source_words) or _wrong_direction(said_words, source_words):
        return "side"
    if _opposite(said, source):
        return "negation"
    return None


def without_source_notes(text: str, cited: list[str], patient: Patient) -> str:
    """Take out a source that the model wrote into the sentence.

    "(C5, C6)" can also be a place in the spine, so brackets stay if the record itself uses one of these as a word.
    """
    def in_record(i: str) -> bool:
        return re.search(rf"\b{i}\b", f"{patient.note} {patient.conversation}") is not None

    def is_source(m: re.Match) -> bool:
        ids = re.findall(r"[NC]\d+", m[1])
        return not any(in_record(i) for i in ids) and all(i in cited or patient.passage(i) for i in ids)

    text = re.sub(r"\s*\{\d*\}", "", _SOURCE_NOTE.sub("", text))
    text = _BRACKETS.sub(lambda m: "" if is_source(m) else m[0], text).strip()
    m = _ID_AFTER_END.search(text)
    if m and m[1].lower() not in _SHORT_FORMS and all(patient.passage(kind + n) for a, n, b in re.findall(r"([NC]?)(\d+)([NC]?)", m[3]) for kind in [a or b]):
        text = text[: m.end(2)]
    m = _ID_AT_END.search(text)
    if m and m[2] in cited and not in_record(m[2]) and not re.search(r"^p?[TC]\d|stage|level|vertebra", m[1], re.I):
        text = text[: m.end(1)]
    m = _LOOSE_NUMBER.search(text)
    if m and m[1].lower() not in _SHORT_FORMS and all(patient.passage(f"N{n}") or patient.passage(f"C{n}") for n in re.findall(r"\d+", m[3])):
        text = text[: m.end(2)]
    text = re.sub(r",(?:\s*,)+", ",", re.sub(r"\s*,?\s*\.", ".", text) if text.endswith((" .", ",.", ", .")) else text).strip(" ,;")
    return text if not text or text[-1] in ".!?" else text + "."


def check(text: str, cited: list[str], patient: Patient, allowed: list[str] | None = None) -> tuple[Statement | None, str | None]:
    """Keep, re-cite or remove one statement."""
    text = without_source_notes(text, cited, patient)
    cited = [c for c in dict.fromkeys(cited) if patient.passage(c)]
    if _unknown_name(text, patient):
        return None, "name"
    why = problem(text, [patient.passage(c) for c in cited])
    if why is None:
        return Statement(text, trim(text, cited, patient)), None
    pool = [p for p in patient.passages if allowed is None or p.id in allowed] or patient.passages
    want = set(tokens(text))
    ranked = sorted(pool, key=lambda p: -len(want & set(tokens(p.text))))[:4]
    for p in ranked:
        if problem(text, [p]) is None:
            return Statement(text, [p.id], corrected=True), None
    if why == "side":
        return None, why  # Two passages together could each lend half of a wrong side.
    for i, p in enumerate(ranked):
        for q in ranked[i + 1:]:
            if problem(text, [p, q]) is None:
                return Statement(text, [p.id, q.id], corrected=True), None
    return None, why


def trim(text: str, cited: list[str], patient: Patient) -> list[str]:
    """Drop cited passages that add nothing, so each link leads somewhere useful."""
    keep = list(cited)
    for c in sorted(cited, key=lambda c: len(set(tokens(text)) & set(tokens(patient.passage(c).text)))):
        rest = [k for k in keep if k != c]
        if rest and problem(text, [patient.passage(k) for k in rest]) is None:
            keep = rest
    return keep


def check_all(items: list[dict], patient: Patient, allowed: list[str] | None = None) -> Checked:
    kept, removed, seen = [], [], []
    for it in items:
        text = str(it.get("text", "")).strip()
        if not text or re.match(r"(?i)^(?:not (?:documented|mentioned|reported|stated|available|specified)|none|n/?a)\b", text):
            continue
        words = set(tokens(text))
        if any(words and len(words & s) / len(words) > 0.85 for s in seen):
            continue  # The same thing said twice.
        s, why = check(text, [str(x) for x in it.get("sources", [])], patient, allowed)
        if s:
            kept.append(s)
            seen.append(words)
        else:
            cited = [str(x) for x in it.get("sources", [])]
            removed.append({"text": without_source_notes(text, cited, patient), "reason": why, "explanation": REASONS[why]})
    return Checked(kept, removed)


__all__ = ["Checked", "REASONS", "Statement", "check", "check_all", "problem", "stem"]
