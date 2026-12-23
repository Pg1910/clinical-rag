"""Build the online copy of the app, which needs no server:  python -m clinical_rag.export

It is written to site/ and shows the saved summaries, answers and benchmark. It cannot write new
ones, because the language model is not there. New questions are answered with a word search (web/search.js).
"""
from __future__ import annotations

import json
import shutil

from clinical_rag.config import ROOT
from clinical_rag.notes import load_patients
from clinical_rag.retrieval import get_retriever
from clinical_rag.server import benchmark, patient_page


def main() -> None:
    out = ROOT / "site"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)
    (out / ".nojekyll").touch()
    data = out / "data"
    (data / "patients").mkdir(parents=True)

    def write(name: str, value) -> None:
        (data / name).write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    pages = [patient_page(p) for p in load_patients().values()]
    write("patients.json", {"patients": [p.label for p in load_patients().values()]})
    for page in pages:
        write(f"patients/{page['id']}.json", page)
    write("benchmark.json", benchmark())
    bm25 = get_retriever().bm25
    write("words.json", {"idf": {w: round(v, 4) for w, v in bm25.idf.items()}, "length": bm25.avgdl, "k1": bm25.k1, "b": bm25.b})
    (out / "config.js").write_text("window.SAVED_COPY = true;\n", encoding="utf-8")
    print(f"site/ written: {len(pages)} patients, {sum(p['report'] is not None for p in pages)} with a summary")


if __name__ == "__main__":
    main()
