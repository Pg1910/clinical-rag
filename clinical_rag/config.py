"""Settings. Each one can be changed with an environment variable or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    model: str = os.getenv("OLLAMA_MODEL", "gemma3:4b")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    temperature: float = float(os.getenv("TEMPERATURE", "0.1"))
    num_ctx: int = int(os.getenv("NUM_CTX", "4096"))
    max_tokens: int = int(os.getenv("NUM_PREDICT", "900"))
    num_gpu: int = int(os.getenv("OLLAMA_NUM_GPU", "-1"))  # Layers on the graphics card. -1 lets Ollama decide.
    timeout: float = float(os.getenv("LLM_TIMEOUT", "300"))
    notes: Path = ROOT / "data" / "clinical_notes.jsonl"
    index: Path = ROOT / "data" / "index"
    reports: Path = ROOT / "data" / "reports"
    results: Path = ROOT / "benchmarks" / "results"


SETTINGS = Settings()
