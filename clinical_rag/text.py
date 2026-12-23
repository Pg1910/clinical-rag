"""Small text helpers shared by the search and by the statement check."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an and any are as at be been being but by can did do does for from had has have he her hers him his how i if in into "
    "is it its me my of on or our she so some than that the their them then there these they this those to was we were what "
    "when where which while who whom why will with would you your about after before during also both each other such very "
    "patient patients doctor".split()
)
NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "sixty": "60", "seventy": "70", "eighty": "80", "ninety": "90",
}
_WORD = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
_TENS = re.compile(r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ](one|two|three|four|five|six|seven|eight|nine)\b")


def stem(w: str) -> str:
    """Strip common endings, so 'fractures' matches 'fracture' and 'treated' matches 'treatment'."""
    for end, new, keep in (("ations", "", 4), ("ation", "", 4), ("ments", "", 4), ("ment", "", 4), ("ingly", "", 4), ("ings", "", 4),
                           ("ies", "y", 2), ("ing", "", 4), ("edly", "", 4), ("ed", "", 3), ("ly", "", 4), ("sses", "ss", 2), ("es", "", 4), ("s", "", 3)):
        if w.endswith(end) and len(w) - len(end) >= keep and not (end == "s" and w.endswith(("ss", "us", "is"))):
            w = w[: len(w) - len(end)] + new
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def _normal(text: str) -> str:
    text = text.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    return _TENS.sub(lambda m: str(int(NUMBER_WORDS[m[1]]) + int(NUMBER_WORDS[m[2]])), text)


def tokens(text: str) -> list[str]:
    """Lower-case word stems without filler words. Number words become digits."""
    out = []
    for w in _WORD.findall(_normal(text)):
        w = NUMBER_WORDS.get(w, w)
        if w[0].isdigit():
            out.append(w.replace(",", "").rstrip("."))
        elif w not in STOPWORDS and len(w) > 1:
            out.append(stem(w))
    return out


def numbers(text: str) -> set[str]:
    """Every number in the text, in one form: 'Three', '3' and '3.0' are the same."""
    out = set()
    for t in tokens(text):
        if t[0].isdigit():
            try:
                out.add(f"{float(t):g}")
            except ValueError:
                out.add(t)
    return out


def sentences(text: str) -> list[tuple[int, int]]:
    """Start and end of each sentence. Avoids splitting after 'Dr.', 'Fig.' or an initial."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])|\n+", text):
        before = text[start:m.start()]
        if re.search(r"(?:\b(?:Dr|Mr|Mrs|Ms|Fig|Figs|vs|No|St|approx|e\.g|i\.e|et al)|\b[A-Z])\.$", before) and "\n" not in m.group():
            continue
        if before.strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans
