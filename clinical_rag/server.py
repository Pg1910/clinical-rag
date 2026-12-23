"""The web server: a small JSON API, and the pages in web/."""
from __future__ import annotations

import json
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from clinical_rag import llm, pipeline
from clinical_rag.config import ROOT, SETTINGS
from clinical_rag.notes import Patient, load_patients
from clinical_rag.retrieval import get_retriever

app = FastAPI(title="Clinical RAG", docs_url="/api/docs", openapi_url="/api/openapi.json")
_one_at_a_time = threading.Lock()  # The model answers one request at a time.


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


def find(patient_id: str) -> Patient:
    p = load_patients().get(patient_id)
    if p is None:
        raise HTTPException(404, "There is no patient with this number.")
    return p


def patient_page(p: Patient) -> dict:
    """Everything the page needs for one patient."""
    f = SETTINGS.reports.parent / "answers" / f"{p.id}.json"
    return {**p.to_dict(), "report": pipeline.saved_report(p.id), "answers": json.loads(f.read_text(encoding="utf-8")) if f.exists() else []}


def benchmark() -> dict:
    out = {}
    for name in ("retrieval", "reports", "checker", "questions"):
        f = SETTINGS.results / f"{name}.json"
        out[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return out


@app.get("/api/status")
def get_status() -> dict:
    return llm.status()


@app.get("/api/patients")
def get_patients() -> dict:
    return {"patients": [p.label for p in load_patients().values()]}


@app.get("/api/patients/{patient_id}")
def get_patient(patient_id: str) -> dict:
    return patient_page(find(patient_id))


@app.post("/api/patients/{patient_id}/report")
def write_report(patient_id: str) -> dict:
    p = find(patient_id)
    with _one_at_a_time:
        r = pipeline.report(p, get_retriever())
    # A summary written by the model is never replaced by the plain fallback.
    if r["written_by"] != "record":
        pipeline.save_report(r)
    return r


@app.post("/api/patients/{patient_id}/ask")
def ask(patient_id: str, q: Question) -> dict:
    p = find(patient_id)
    with _one_at_a_time:
        return pipeline.answer(p, get_retriever(), " ".join(q.question.split()))


@app.get("/api/benchmark")
def get_benchmark() -> dict:
    return benchmark()


@app.exception_handler(Exception)
def unexpected(_, exc: Exception) -> JSONResponse:
    return JSONResponse({"detail": f"Something went wrong: {type(exc).__name__}"}, status_code=500)


@app.middleware("http")
async def always_check_for_updates(request, call_next):
    """After an update of the app, browsers must not keep showing the old page."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
