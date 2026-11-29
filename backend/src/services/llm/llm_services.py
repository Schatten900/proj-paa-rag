import json
import math
import re
from dataclasses import dataclass

import requests
from ...config.settings import settings


class LlmResponseError(ValueError):
    pass


@dataclass(frozen=True)
class LlmAnswer:
    message: str
    confidence: float
    origin: list[str]


_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "message": {"type": "string", "minLength": 1},
        "confidence": {"type": "number", "minimum": 0, "maximum": 100},
        "origin": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "uniqueItems": True,
        },
    },
    "required": ["message", "confidence", "origin"],
    "additionalProperties": False,
}
_CITATION_PATTERN = re.compile(r"\[document_id=([^\]]+)\]")


class LlmService:
    def __init__(self):
        pass

    def generate(self, prompt: str, allowed_citation_ids: set[str]) -> LlmAnswer:
        url = f"{settings.OLLAMA_URL}/api/generate"
        payload = {
            "model": settings.OLLAMA_LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": _RESPONSE_SCHEMA,
            "options": {
                "temperature": 0.4,
                "num_predict": 256,
            }
        }

        response = requests.post(url, json=payload, timeout=300)
        response.raise_for_status()
        raw_answer = response.json().get("response")
        if not isinstance(raw_answer, str):
            raise LlmResponseError("O Ollama não retornou o campo 'response' textual.")

        try:
            data = json.loads(raw_answer)
        except json.JSONDecodeError as exc:
            raise LlmResponseError("O Ollama retornou uma resposta que não é JSON válido.") from exc

        if not isinstance(data, dict) or set(data) != {"message", "confidence", "origin"}:
            raise LlmResponseError(
                "A resposta do Ollama deve conter somente message, confidence e origin."
            )

        message = data["message"]
        confidence = data["confidence"]
        origin = data["origin"]
        if not isinstance(message, str) or not message.strip():
            raise LlmResponseError("'message' deve ser uma string não vazia.")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 100
        ):
            raise LlmResponseError("'confidence' deve ser um número entre 0 e 100.")
        if (
            not isinstance(origin, list)
            or any(not isinstance(document_id, str) or not document_id.strip()
                   for document_id in origin)
            or len(origin) != len(set(origin))
        ):
            raise LlmResponseError("'origin' deve ser uma lista de IDs únicos e não vazios.")

        cited_ids = list(dict.fromkeys(
            citation.strip()
            for citation in _CITATION_PATTERN.findall(message)
            if citation.strip()
        ))
        if any(document_id not in allowed_citation_ids for document_id in cited_ids):
            raise LlmResponseError("A resposta citou um document_id que não foi recuperado.")
        if origin != cited_ids:
            raise LlmResponseError(
                "'origin' deve corresponder, na mesma ordem, às citações da mensagem."
            )
        if allowed_citation_ids and confidence >= 75 and not cited_ids:
            raise LlmResponseError(
                "Uma resposta confiante deve citar ao menos um documento recuperado."
            )

        return LlmAnswer(message.strip(), float(confidence), origin)