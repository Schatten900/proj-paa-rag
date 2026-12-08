import requests

from src.services.rag.embedding_services import EmbeddingService


def http_400() -> requests.HTTPError:
    response = requests.Response()
    response.status_code = 400
    response._content = b'{"error":"input too large"}'
    return requests.HTTPError("400 Client Error", response=response)


def test_embed_documents_splits_a_batch_when_ollama_returns_400(monkeypatch):
    service = EmbeddingService()
    calls = []

    def fake_post(texts):
        calls.append(len(texts))
        if len(texts) > 2:
            raise http_400()
        return [[0.1] for _ in texts]

    monkeypatch.setattr(service, "_post", fake_post)

    vectors = service.embed_documents(["a", "b", "c", "d", "e"], batch_size=5)

    assert len(vectors) == 5
    assert calls == [5, 2, 3, 1, 2]


def test_embed_documents_truncates_a_single_text_that_still_fails(monkeypatch):
    service = EmbeddingService()
    received = []

    def fake_post(texts):
        received.append(texts[0])
        if len(texts[0]) > 4000:
            raise http_400()
        return [[0.1]]

    monkeypatch.setattr(service, "_post", fake_post)

    vectors = service.embed_documents(["x" * 5000], batch_size=1)

    assert len(vectors) == 1
    assert len(received[0]) > 4000
    assert len(received[-1]) <= 4000
