"""Find the passages in one patient's record that answer a question.

Two searches run side by side: BM25 matches words, and sentence embeddings in a
FAISS index match meaning. Both look only inside the chosen patient's record, so a
passage from somebody else can never be returned. The two results are combined by
rank (reciprocal rank fusion), which needs no guess about how their scores compare.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from clinical_rag.config import SETTINGS
from clinical_rag.notes import Passage, Patient, load_patients
from clinical_rag.text import tokens

# Chosen on the tuning patients only (see benchmarks/retrieval.py).
RANK_OFFSET = 10  # How fast the value of a place in the ranking falls.
MEANING = 0.6  # Weight of the meaning search next to the word search.
NOTE = 0.2  # Extra for the clinical note, which says things more precisely than the conversation.
QUERY = "Represent this sentence for searching relevant passages: "  # The embedding model expects this before a question.

# What each part of a SOAP note needs to know. One search is run per question.
SECTIONS: dict[str, dict] = {
    "subjective": {
        "title": "What the patient reported",
        "questions": ["Why did the patient come in, and what symptoms were reported?", "How long have the symptoms lasted and how did they change?", "What is the past medical, surgical and family history?"],
        "cues": ["complain", "report", "history", "symptom", "pain", "since", "ago", "began", "started", "previous", "denied", "presented"],
    },
    "objective": {
        "title": "Examination and tests",
        "questions": ["What did the physical examination find?", "What were the laboratory test results?", "What did imaging, such as X-ray, CT, MRI or ultrasound, or a biopsy show?"],
        "cues": ["examination", "revealed", "showed", "mg", "mmhg", "level", "normal", "elevated", "ct", "mri", "radiograph", "biopsy", "blood", "ultrasound", "scan", "laboratory"],
    },
    "assessment": {
        "title": "Diagnosis",
        "questions": ["What was the diagnosis?", "What did the findings suggest or confirm?"],
        "cues": ["diagnos", "consistent with", "suggest", "confirm", "impression", "suspect", "syndrome", "disease", "differential"],
    },
    "plan": {
        "title": "Treatment and follow-up",
        "questions": ["What treatment, medication or surgery was given?", "What was the outcome, and what follow-up was planned?"],
        "cues": ["treat", "surgery", "underwent", "performed", "started on", "dose", "therapy", "follow-up", "discharge", "months later", "recover", "medication", "prescribed"],
    },
}


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def ranks(x: np.ndarray) -> np.ndarray:
    """0 for the best score, 1 for the next, and so on."""
    out = np.empty(len(x), int)
    out[np.argsort(-x, kind="stable")] = np.arange(len(x))
    return out


def fuse(words: np.ndarray, meaning: np.ndarray, is_note: np.ndarray, offset=RANK_OFFSET, weight=MEANING, note=NOTE) -> np.ndarray:
    return (1 / (offset + ranks(words)) + weight / (offset + ranks(meaning))) * (1 + note * is_note)


class Retriever:
    def __init__(self, patients: dict[str, Patient] | None = None):
        self.patients = patients or load_patients()
        self.flat: list[Passage] = []
        self.range: dict[str, tuple[int, int]] = {}
        for p in self.patients.values():
            self.range[p.id] = (len(self.flat), len(self.flat) + len(p.passages))
            self.flat += p.passages
        self.bm25 = BM25Okapi([tokens(p.text) or ["_"] for p in self.flat])
        self._model = None
        self._lock = threading.Lock()
        vectors = self._vectors()
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)

    def _vectors(self) -> np.ndarray:
        """Embeddings are saved, and made again only if the passages or the model changed."""
        file, meta = SETTINGS.index / "vectors.npy", SETTINGS.index / "meta.json"
        total = sum(len(p.text) for p in self.flat)
        key = {"model": SETTINGS.embed_model, "passages": len(self.flat), "characters": total}
        if file.exists() and meta.exists() and json.loads(meta.read_text()) == key:
            return np.load(file).astype(np.float32)
        v = self.embed([p.text for p in self.flat])
        SETTINGS.index.mkdir(parents=True, exist_ok=True)
        np.save(file, v.astype(np.float16))
        meta.write_text(json.dumps(key))
        return v

    def embed(self, texts: list[str], question: bool = False) -> np.ndarray:
        if question and "bge" in SETTINGS.embed_model.lower():
            texts = [QUERY + t for t in texts]
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(SETTINGS.embed_model, device="cpu")
            return np.asarray(self._model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), np.float32)

    def scores(self, patient_id: str, question: str, vector: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Word score and meaning score for every passage of one patient."""
        a, b = self.range[patient_id]
        words = np.asarray(self.bm25.get_batch_scores(tokens(question) or ["_"], list(range(a, b))), np.float32)
        sel = faiss.SearchParameters(sel=faiss.IDSelectorRange(a, b))
        vector = self.embed([question], question=True) if vector is None else vector
        sim, ids = self.faiss.search(vector, b - a, params=sel)
        meaning = np.zeros(b - a, np.float32)
        meaning[ids[0] - a] = sim[0]
        return words, meaning

    def search(self, patient_id: str, question: str, k: int = 5, section: str | None = None) -> list[Hit]:
        words, meaning = self.scores(patient_id, question)
        passages = self.patients[patient_id].passages
        s = fuse(words, meaning, np.array([p.id[0] == "N" for p in passages]))
        if section:
            s = s * np.array([self._section_boost(p, section) for p in passages], np.float32)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(passages[i], float(s[i])) for i in order]

    @staticmethod
    def _section_boost(p: Passage, section: str) -> float:
        """Prefer passages that use the words this part of a clinical note usually has."""
        low = p.text.lower()
        return 1 + 0.05 * min(sum(c in low for c in SECTIONS[section]["cues"]), 4)

    def for_section(self, patient_id: str, section: str, per_question: int = 4) -> list[Hit]:
        """The best passages for each question of a section, without repeats, in reading order."""
        best: dict[str, Hit] = {}
        for q in SECTIONS[section]["questions"]:
            for h in self.search(patient_id, q, per_question, section):
                if h.passage.id not in best or h.score > best[h.passage.id].score:
                    best[h.passage.id] = h
        order = {p.id: i for i, p in enumerate(self.patients[patient_id].passages)}
        return sorted(best.values(), key=lambda h: order[h.passage.id])


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
