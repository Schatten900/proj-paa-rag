import os
from types import SimpleNamespace
from unittest.mock import Mock

# Evita depender do host "qdrant" (só existe dentro do Docker). O QdrantClient não
# conecta no import; no máximo avisa que não conseguiu checar a versão do servidor.
os.environ.setdefault("QDRANT_URL", "http://127.0.0.1:6333")

import pytest

from src import main


@pytest.fixture
def client():
    main.app.config["TESTING"] = True
    return main.app.test_client()


class RecordingRunner:
    """Substitui o JobRunner: registra a chamada em vez de abrir uma thread."""

    def __init__(self, accept=True):
        self.accept = accept
        self.calls = []

    def start(self, name, fn, **kwargs):
        self.calls.append((name, fn, kwargs))
        return self.accept


def test_health_is_a_post_route(client):
    assert client.get("/health").status_code == 405

    response = client.post("/health")

    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_dataset_inspect_returns_the_loader_report(client, monkeypatch):
    monkeypatch.setattr(main.dataset_loader_service, "inspect",
                        lambda: {"columns": ["text", "id"], "text_column_found": True})

    response = client.get("/dataset/inspect")

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["columns"] == ["text", "id"]


def test_dataset_inspect_reports_errors_as_json(client, monkeypatch):
    def broken():
        raise RuntimeError("Couldn't reach the Hub")

    monkeypatch.setattr(main.dataset_loader_service, "inspect", broken)

    response = client.get("/dataset/inspect")

    assert response.status_code == 500
    assert "Couldn't reach the Hub" in response.get_json()["error"]


def test_ingest_w2v_starts_the_training_job_with_max_docs(client, monkeypatch):
    runner = RecordingRunner()
    monkeypatch.setattr(main, "job_runner", runner)

    response = client.post("/ingest/w2v?max_docs=7")

    assert response.status_code == 202
    assert response.get_json() == {"status": "started"}
    name, fn, kwargs = runner.calls[0]
    assert name == "w2v"
    assert fn == main.ingestion_service.train_word2vec
    assert kwargs == {"max_documents": 7}


def test_ingest_w2v_without_max_docs_uses_the_configured_limit(client, monkeypatch):
    runner = RecordingRunner()
    monkeypatch.setattr(main, "job_runner", runner)

    client.post("/ingest/w2v")

    assert runner.calls[0][2] == {"max_documents": None}


@pytest.mark.parametrize("path", ["/ingest", "/ingest/index"])
def test_both_ingest_routes_start_the_index_job(client, monkeypatch, path):
    runner = RecordingRunner()
    monkeypatch.setattr(main, "job_runner", runner)

    response = client.post(f"{path}?max_docs=50&start_doc=10")

    assert response.status_code == 202
    name, fn, kwargs = runner.calls[0]
    assert name == "index"
    assert fn == main.ingestion_service.ingest
    assert kwargs == {"max_documents": 50, "start_doc": 10}


def test_ingest_defaults_start_doc_to_zero(client, monkeypatch):
    runner = RecordingRunner()
    monkeypatch.setattr(main, "job_runner", runner)

    client.post("/ingest")

    assert runner.calls[0][2] == {"max_documents": None, "start_doc": 0}


@pytest.mark.parametrize("path", ["/ingest/w2v", "/ingest", "/ingest/index"])
def test_ingest_routes_answer_409_while_another_job_is_running(client, monkeypatch, path):
    monkeypatch.setattr(main, "job_runner", RecordingRunner(accept=False))

    response = client.post(path)

    assert response.status_code == 409
    assert response.get_json() == {"status": "busy"}


def test_ingest_status_merges_job_state_and_progress(client, monkeypatch):
    class Snapshot:
        def snapshot(self):
            return {"status": "running", "job": "index"}

    monkeypatch.setattr(main, "job_runner", Snapshot())
    monkeypatch.setattr(main.ingestion_service, "progress", {"chunks_per_s": 4.2})

    body = client.get("/ingest/status").get_json()

    assert body["status"] == "running"
    assert body["job"] == "index"
    assert body["progress"] == {"chunks_per_s": 4.2}


def test_chat_forwards_search_options(client, monkeypatch):
    point = SimpleNamespace(
        id="point-1",
        payload={
            "content": "As estrelas se formam em nuvens de gás.",
            "document_id": "doc-17",
            "source": "dataset",
            "url": "https://example.test/doc-17",
            "chunk_index": 2,
            "section": "Estrelas",
        },
        score=0.91,
    )
    retrieve = Mock(return_value=[point])
    build = Mock(return_value="prompt")
    generate = Mock(return_value="resposta")
    monkeypatch.setattr(main.rag_service, "retrieve", retrieve)
    monkeypatch.setattr(main.prompt_builder_service, "build", build)
    monkeypatch.setattr(main.llm_service, "generate", generate)

    response = client.post("/chat", json={
        "message": "pergunta",
        "using": "w2v_avg",
        "limit": 7,
        "exact": False,
        "hnsw_ef": 64,
    })

    assert response.status_code == 200
    retrieve.assert_called_once_with(
        "pergunta",
        using="w2v_avg",
        limit=7,
        exact=False,
        hnsw_ef=64,
    )
    generate.assert_called_once_with("prompt")
    assert response.get_json()["status"] == "ok"
    assert response.get_json()["answer"] == "resposta"
    assert response.get_json()["confidence"] is None
    assert response.get_json()["sources"] == [{
        "document": "dataset",
        "section": "Estrelas",
        "retrieval_score": 0.91,
    }]
    prompt_context = build.call_args.args[1][0]
    assert "[document_id=doc-17" in prompt_context
    assert point.payload["content"] in prompt_context


def test_chat_defaults_to_sentence_and_hnsw(client, monkeypatch):
    trace = SimpleNamespace(answer="resposta", sources=[])
    chat = Mock(return_value=trace)
    monkeypatch.setattr(main.chat_service, "chat_with_trace", chat)

    response = client.post("/chat", json={"message": "pergunta"})

    assert response.status_code == 200
    assert response.get_json()["answer"] == "resposta"
    assert response.get_json()["confidence"] is None
    assert response.get_json()["sources"] == []
    chat.assert_called_once_with(
        "pergunta",
        using=main.settings.VEC_SENTENCE,
        limit=3,
        exact=False,
        hnsw_ef=None,
    )


def test_chat_returns_actionable_error_when_word2vec_cannot_embed_query(client, monkeypatch):
    from src.services.rag.rag_services import QueryEmbeddingError

    monkeypatch.setattr(
        main.chat_service,
        "chat_with_trace",
        Mock(side_effect=QueryEmbeddingError("Word2Vec não reconhece as palavras.")),
    )

    response = client.post("/chat", json={
        "message": "pergunta em português",
        "using": "w2v_avg",
    })

    assert response.status_code == 422
    assert "Word2Vec não reconhece" in response.get_json()["error"]


@pytest.mark.parametrize("options", [
    {"using": "desconhecido"},
    {"exact": "true"},
    {"limit": 0},
    {"hnsw_ef": -1},
    {"hnsw_ef": 1.5},
    {"exact": True, "hnsw_ef": 64},
])
def test_chat_rejects_invalid_search_options(client, monkeypatch, options):
    chat = Mock()
    monkeypatch.setattr(main.chat_service, "chat_with_trace", chat)

    response = client.post("/chat", json={"message": "pergunta", **options})

    assert response.status_code == 400
    assert "error" in response.get_json()
    chat.assert_not_called()