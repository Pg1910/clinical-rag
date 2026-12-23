"""Talk to a language model that runs on this computer through Ollama."""
from __future__ import annotations

import json
import time

import httpx

from clinical_rag.config import SETTINGS


TRIES = 3


class ModelUnavailable(RuntimeError):
    """Ollama is not running, or the model has not been downloaded."""


def status() -> dict:
    """Whether the model can be used right now, and if not, what to do about it."""
    try:
        r = httpx.get(f"{SETTINGS.ollama_url}/api/tags", timeout=2)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return {"ready": False, "model": SETTINGS.model, "hint": "Ollama is not running."}
    if SETTINGS.model in names or f"{SETTINGS.model}:latest" in names:
        return {"ready": True, "model": SETTINGS.model, "hint": ""}
    return {"ready": False, "model": SETTINGS.model, "hint": f"Run: ollama pull {SETTINGS.model}"}


def generate(prompt: str, schema: dict, max_tokens: int | None = None) -> tuple[dict, dict]:
    """Ask for JSON that fits the schema. Returns the data and the timing.

    A small model sometimes gets stuck repeating a space until it is cut off, and Ollama then
    answers with an error. It is asked again with a small penalty on repetition, which frees it.
    """
    gpu = {} if SETTINGS.num_gpu < 0 else {"num_gpu": SETTINGS.num_gpu}
    start = time.perf_counter()
    best, failed = None, None
    for attempt in range(TRIES):
        body = {
            "model": SETTINGS.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "stream": False,
            "options": {"temperature": SETTINGS.temperature, "repeat_penalty": round(1 + 0.1 * attempt, 1), "num_ctx": SETTINGS.num_ctx, "num_predict": max_tokens or SETTINGS.max_tokens, "seed": 7 + attempt, **gpu},
        }
        try:
            r = httpx.post(f"{SETTINGS.ollama_url}/api/chat", json=body, timeout=httpx.Timeout(SETTINGS.timeout, connect=3))
            r.raise_for_status()
            reply = r.json()
            text = reply["message"]["content"]
        except httpx.HTTPStatusError as e:
            if e.response.status_code < 500:
                raise ModelUnavailable(str(e)) from e
            failed = e
            continue
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise ModelUnavailable(str(e) or type(e).__name__) from e
        data = read_json(text)
        if best is None or len(json.dumps(data)) > len(json.dumps(best)):
            best = data
        if reply.get("done_reason") != "length":
            best = data
            break
    if best is None:
        raise ModelUnavailable(str(failed)) from failed
    return best, {"seconds": round(time.perf_counter() - start, 2), "tries": attempt + 1}


def read_json(text: str) -> dict:
    """Read the reply. If it was cut off part way, keep every complete item before the cut."""
    text = text[text.find("{"):] if "{" in text else "{}"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for end in range(len(text), 0, -1):
        if text[end - 1] != "}":
            continue
        head = text[:end]
        closers, in_string, escaped = [], False, False
        for ch in head:
            if in_string:
                in_string = escaped or ch != '"'
                escaped = ch == "\\" and not escaped
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                closers.append("}" if ch == "{" else "]")
            elif ch in "}]" and closers:
                closers.pop()
        try:
            return json.loads(head + "".join(reversed(closers)))
        except json.JSONDecodeError:
            continue
    return {}
