"""The connection to Ollama: retries when the model gets stuck, and reading a reply that was cut off."""
import httpx
import pytest

from clinical_rag import llm

GOOD = '{"found": true, "answer": [{"text": "Yes.", "sources": ["N1"]}]}'


def play(monkeypatch, replies):
    asked = []

    def post(url, json, timeout):
        asked.append(json["options"])
        status, text, reason = replies[len(asked) - 1]
        return httpx.Response(status, json={"message": {"content": text}, "done_reason": reason}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", post)
    return asked


@pytest.mark.parametrize("first", [(500, "", ""), (200, '{"found": true, "answer": [    ', "length")])
def test_a_stuck_model_is_asked_again(monkeypatch, first):
    asked = play(monkeypatch, [first, (200, GOOD, "stop")])
    data, spent = llm.generate("?", {})
    assert data["answer"][0]["text"] == "Yes." and spent["tries"] == 2
    assert asked[0]["repeat_penalty"] == 1 and asked[1]["repeat_penalty"] > 1


def test_the_fullest_reply_is_kept_if_every_try_is_cut_off(monkeypatch):
    play(monkeypatch, [(200, "{", "length"), (200, GOOD[:-2] + ", {", "length"), (200, "{", "length")])
    data, _ = llm.generate("?", {})
    assert data["answer"] == [{"text": "Yes.", "sources": ["N1"]}]


def test_errors_are_reported(monkeypatch):
    play(monkeypatch, [(500, "", "")] * 3)
    with pytest.raises(llm.ModelUnavailable):
        llm.generate("?", {})
    asked = play(monkeypatch, [(404, "", "")] * 3)
    with pytest.raises(llm.ModelUnavailable):
        llm.generate("?", {})
    assert len(asked) == 1, "a missing model is not asked again"
