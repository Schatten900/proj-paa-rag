import json
from unittest.mock import Mock

import pytest

from src.services.llm.llm_services import LlmAnswer, LlmResponseError, LlmService


def _mock_ollama(monkeypatch, response_text):
    response = Mock()
    response.json.return_value = {"response": response_text}
    post = Mock(return_value=response)
    monkeypatch.setattr("src.services.llm.llm_services.requests.post", post)
    return post


def test_generate_returns_structured_answer_and_sends_schema(monkeypatch):
    post = _mock_ollama(monkeypatch, json.dumps({
        "message": "Resposta [document_id=doc-1]",
        "confidence": 92,
        "origin": ["doc-1"],
    }))

    answer = LlmService().generate("prompt", {"doc-1"})

    assert answer == LlmAnswer(
        "Resposta [document_id=doc-1]", 92.0, ["doc-1"]
    )
    assert post.call_args.kwargs["json"]["format"]["required"] == [
        "message", "confidence", "origin"
    ]


@pytest.mark.parametrize(("response_text", "error"), [
    ("não é JSON", "JSON válido"),
    (
        json.dumps({
            "message": "Resposta",
            "confidence": 101,
            "origin": [],
        }),
        "entre 0 e 100",
    ),
    (
        json.dumps({
            "message": "Resposta [document_id=fora-do-contexto]",
            "confidence": 90,
            "origin": ["fora-do-contexto"],
        }),
        "não foi recuperado",
    ),
    (
        json.dumps({
            "message": "Resposta [document_id=doc-1]",
            "confidence": 90,
            "origin": [],
        }),
        "corresponder",
    ),
])
def test_generate_rejects_invalid_answers(monkeypatch, response_text, error):
    _mock_ollama(monkeypatch, response_text)

    with pytest.raises(LlmResponseError, match=error):
        LlmService().generate("prompt", {"doc-1"})
