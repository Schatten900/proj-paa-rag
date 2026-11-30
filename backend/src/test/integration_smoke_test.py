"""Teste de fumaça da Fase 6 contra os serviços REAIS (docker compose já no ar).

Roda no host, só por HTTP (não precisa de `docker exec`). Desligado por padrão:

    RUN_INTEGRATION=1 python -m pytest src/test/integration_smoke_test.py -v -s

Os testes são ordenados (01..05): cada um depende do anterior.
Variáveis opcionais: BACKEND_URL, QDRANT_HTTP_URL, OLLAMA_HTTP_URL, SMOKE_MAX_DOCS,
SMOKE_JOB_TIMEOUT.
"""
import os
import time

import pytest
import requests

from src.config.settings import settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1",
                       reason="defina RUN_INTEGRATION=1 (requer `docker compose up`)"),
]

BACKEND = os.getenv("BACKEND_URL", "http://localhost:5000")
QDRANT = os.getenv("QDRANT_HTTP_URL", "http://localhost:6333")
OLLAMA = os.getenv("OLLAMA_HTTP_URL", "http://localhost:11435")     # porta do host no compose
SMOKE_DOCS = int(os.getenv("SMOKE_MAX_DOCS", "20"))
JOB_TIMEOUT = int(os.getenv("SMOKE_JOB_TIMEOUT", "1800"))


def wait_for_job(timeout=JOB_TIMEOUT, poll=2.0):
    """Espera o job em segundo plano terminar e devolve o estado final."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = requests.get(f"{BACKEND}/ingest/status", timeout=30).json()
        if state["status"] in ("done", "error"):
            return state
        print(f"   ... {state.get('job')}: {state.get('progress')}")
        time.sleep(poll)
    raise AssertionError(f"job não terminou em {timeout}s")


def start_job(path):
    """Dispara um job; se houver outro rodando (409), espera e tenta de novo."""
    response = requests.post(f"{BACKEND}{path}", timeout=30)
    if response.status_code == 409:
        wait_for_job()
        response = requests.post(f"{BACKEND}{path}", timeout=30)
    assert response.status_code == 202, response.text
    return response


def test_01_services_are_up():
    health = requests.post(f"{BACKEND}/health", timeout=10)
    assert health.status_code == 200, "backend fora do ar: veja `docker compose logs backend`"

    tags = requests.get(f"{OLLAMA}/api/tags", timeout=10).json()
    names = [model["name"] for model in tags.get("models", [])]
    assert any(name.startswith(settings.OLLAMA_EMBEDDING_MODEL) for name in names), \
        f"modelo {settings.OLLAMA_EMBEDDING_MODEL!r} ainda não baixado; Ollama tem: {names}"

    assert requests.get(f"{QDRANT}/collections", timeout=10).status_code == 200


def test_02_dataset_has_the_text_column():
    response = requests.get(f"{BACKEND}/dataset/inspect", timeout=300)
    body = response.json()

    assert response.status_code == 200, body
    print("\n   colunas:", body["columns"])
    assert body["text_column_found"], \
        f"coluna {body['text_column']!r} ausente; defina HF_TEXT_COLUMN com uma de {body['columns']}"


def test_03_word2vec_training():
    start_job(f"/ingest/w2v?max_docs={SMOKE_DOCS}")

    state = wait_for_job()

    assert state["status"] == "done", state.get("trace") or state
    assert state["result"]["vocab_size"] > 0
    print("\n   w2v:", state["result"])


def test_04_indexing():
    start_job(f"/ingest/index?max_docs={SMOKE_DOCS}")

    state = wait_for_job()

    assert state["status"] == "done", state.get("trace") or state
    assert state["result"]["points_saved"] > 0
    assert state["result"]["collection_status"].lower().endswith("green")
    print("\n   index:", state["result"])


def test_05_collection_in_qdrant():
    info = requests.get(f"{QDRANT}/collections/{settings.QDRANT_COLLECTION}", timeout=10).json()["result"]

    assert info["status"] == "green"
    assert info["points_count"] > 0
    vectors = info["config"]["params"]["vectors"]
    assert vectors[settings.VEC_SENTENCE]["size"] == settings.SENT_DIM
    assert vectors[settings.VEC_W2V]["size"] == settings.W2V_DIM

    scroll = requests.post(
        f"{QDRANT}/collections/{settings.QDRANT_COLLECTION}/points/scroll",
        json={"limit": 1, "with_payload": True}, timeout=10).json()
    payload = scroll["result"]["points"][0]["payload"]
    assert {"content", "document_id", "source", "chunk_index"} <= set(payload)