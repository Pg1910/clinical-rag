"""Search, summary, answers and the web server, with a stand-in for both models."""
import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from clinical_rag import llm, pipeline, server
from clinical_rag.config import SETTINGS
from clinical_rag.notes import load_patients
from clinical_rag.retrieval import SECTIONS, Retriever
from clinical_rag.text import tokens


class WordRetriever(Retriever):
    """Counts words instead of running the embedding model, so the tests need no download."""

    def _vectors(self):
        return self.embed([p.text for p in self.flat])

    def embed(self, texts, question=False):
        v = np.zeros((len(texts), 512), np.float32)
        for i, t in enumerate(texts):
            for w in tokens(t):
                v[i, zlib.crc32(w.encode()) % 512] += 1
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)


@pytest.fixture(scope="module")
def retriever():
    return WordRetriever(dict(list(load_patients().items())[:12]))


@pytest.fixture
def client(retriever, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "get_retriever", lambda: retriever)
    monkeypatch.setattr(pipeline, "save_report", lambda r: None)
    return TestClient(server.app)


@pytest.fixture
def no_model(monkeypatch):
    def stop(*a, **k):
        raise llm.ModelUnavailable("off")

    monkeypatch.setattr(llm, "generate", stop)


def first(retriever):
    return next(iter(retriever.patients))


def test_search_stays_inside_one_patient(retriever):
    for pid, p in retriever.patients.items():
        own = {x.text for x in p.passages}
        for name in SECTIONS:
            hits = retriever.for_section(pid, name)
            assert hits and all(h.passage.text in own for h in hits)


def test_every_patient_opens(client):
    rows = client.get("/api/patients").json()["patients"]
    assert len(rows) == 80
    for r in rows:
        d = client.get(f"/api/patients/{r['id']}").json()
        assert d["passages"] and d["note"] and r["reason"]


def test_without_a_model_the_record_is_quoted(client, retriever, no_model):
    pid = first(retriever)
    d = client.post(f"/api/patients/{pid}/report").json()
    assert d["written_by"] == "record" and not d["removed"]
    p = retriever.patients[pid]
    for s in (s for sec in d["sections"] for s in sec["statements"]):
        source = " ".join(p.passage(s["sources"][0]).text.split())
        assert s["text"] in source


def test_an_invented_statement_never_reaches_the_page(client, retriever, monkeypatch):
    pid = first(retriever)
    p = retriever.patients[pid]
    a, b = 0, p.passages[0].text.find(". ") + 1
    true = p.passages[0].text[a:b or None]

    def model(prompt, schema, max_tokens=None):
        return {"subjective": [{"text": true, "sources": ["N1"]}, {"text": "The patient was given 875 mg of amoxicillin.", "sources": ["N1"]}], "objective": [], "assessment": [], "plan": []}, {"seconds": 0.1}

    monkeypatch.setattr(llm, "generate", model)
    d = client.post(f"/api/patients/{pid}/report").json()
    assert [s["text"] for s in d["sections"][0]["statements"]] == [true.strip()]
    assert len(d["removed"]) == 1 and "amoxicillin" in d["removed"][0]["text"]
    assert d["counts"] == {"written": 2, "kept": 1, "removed": 1, "corrected": 0}


def test_an_answer_that_fails_the_check_becomes_no_answer(client, retriever, monkeypatch):
    monkeypatch.setattr(llm, "generate", lambda *a, **k: ({"found": True, "answer": [{"text": "The biopsy showed melanoma of the scalp.", "sources": ["N1"]}]}, {"seconds": 0.1}))
    d = client.post(f"/api/patients/{first(retriever)}/ask", json={"question": "What did the biopsy show?"}).json()
    assert d["found"] is False and d["statements"] == [] and d["closest"]


@pytest.mark.parametrize("body, code", [({"question": ""}, 422), ({"question": "x" * 301}, 422), ({}, 422)])
def test_bad_questions_are_refused(client, retriever, body, code):
    assert client.post(f"/api/patients/{first(retriever)}/ask", json=body).status_code == code


@pytest.mark.parametrize("path", ["/api/patients/0", "/api/patients/..%2F..%2F.env"])
def test_unknown_patient(client, path):
    assert client.get(path).status_code == 404


def test_cut_off_reply_is_still_read():
    assert llm.read_json('{"a": [{"text": "one"}, {"text": "tw') == {"a": [{"text": "one"}]}


def test_pages_load(client):
    page = client.get("/").text
    for name in re.findall(r'(?:src|href)="((?!data:|http|#)[^"]+)"', page):
        assert client.get("/" + name).status_code == 200, name
    assert client.get("/api/status").json()["model"] == SETTINGS.model


def test_ordinary_questions_are_never_turned_away_as_unrelated():
    from clinical_rag.pipeline import is_general

    for q in ("Why did the patient come to the hospital?", "What is the patient's past medical history?", "What did the examination show?", "What was the diagnosis?", "What treatment was given?", "What follow-up was planned?"):
        assert is_general(q), q
    for q in ("Does the patient have any drug allergies?", "What did the MRI show?", "Is there a family history of cancer?", "What was the outcome of the knee surgery?", "Tell me about the patient"):
        assert not is_general(q), q
