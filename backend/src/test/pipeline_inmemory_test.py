"""Pipeline completo da Fase atual sem rede: dataset falso -> Word2Vec real -> chunks ->
vetores nomeados -> Qdrant em memória (modo local do qdrant-client) -> busca."""
import zlib

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.config.settings import settings
from src.repositories.qdrant_repository import QdrantRepository
from src.services.rag.ingestion_services import IngestionService
from src.services.rag.word2vec_services import Word2VecService, tokenize
from src.services.spliter.dataset_loader_service import DatasetLoaderService
from src.services.spliter.markdown_services import MarkdownService
from src.services.spliter.spliter_services import SpliterService

LOADER_MODULE = "src.services.spliter.dataset_loader_service"

TOPICS = {
    "astronomia": "A galáxia contém bilhões de estrelas e planetas distantes no universo.",
    "biologia": "A célula é a unidade básica da vida e contém material genético.",
    "quimica": "Os átomos formam moléculas por meio de ligações químicas entre elétrons.",
}


class HashEmbedder:
    """Embedding determinístico (bag of words por hash): substitui o Ollama nos testes."""

    def __init__(self, dim):
        self.dim = dim

    def _vector(self, text):
        vector = np.zeros(self.dim)
        for token in tokenize(text):
            vector[zlib.crc32(token.encode()) % self.dim] += 1.0
        return vector.tolist()

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SENT_DIM", 32)
    monkeypatch.setattr(settings, "W2V_DIM", 8)
    monkeypatch.setattr(settings, "W2V_MODEL_PATH", str(tmp_path / "w2v.kv"))
    monkeypatch.setattr(settings, "W2V_CORPUS_PATH", str(tmp_path / "corpus.txt"))

    # ids únicos: o ID do ponto é derivado de "document_id:chunk_index"
    rows = [{"id": f"{name}-{copy}", "text": (text + " ") * 8, "url": f"http://exemplo/{name}"}
            for copy in range(3) for name, text in TOPICS.items()]
    monkeypatch.setattr(f"{LOADER_MODULE}.load_dataset",
                        lambda name, split=None, streaming=None: iter(list(rows)))

    word2vec = Word2VecService()
    embedders = {settings.VEC_SENTENCE: HashEmbedder(32), settings.VEC_W2V: word2vec}
    repository = QdrantRepository(QdrantClient(":memory:"))
    loader = DatasetLoaderService("org/dataset", max_documents=None)
    service = IngestionService(loader, MarkdownService(), SpliterService(embedders),
                               repository, word2vec)
    return service, repository, embedders


def test_full_ingestion_flow_stores_two_named_vectors_per_chunk(pipeline):
    service, repository, _ = pipeline

    service.train_word2vec()
    result = service.ingest()

    assert result["points_saved"] > 0
    assert repository.client.count(repository.collection_name).count == result["points_saved"]

    point = repository.client.scroll(repository.collection_name, limit=1,
                                     with_vectors=True)[0][0]
    assert set(point.vector) == {settings.VEC_SENTENCE, settings.VEC_W2V}
    assert len(point.vector[settings.VEC_SENTENCE]) == 32
    assert len(point.vector[settings.VEC_W2V]) == 8
    assert {"content", "document_id", "source", "chunk_index", "url"} <= set(point.payload)


def test_reingesting_does_not_duplicate_points(pipeline):
    service, repository, _ = pipeline
    service.train_word2vec()

    first = service.ingest()
    second = service.ingest()

    assert second["points_saved"] == first["points_saved"]
    assert repository.client.count(repository.collection_name).count == first["points_saved"]


def test_sentence_search_keeps_chunks_without_word2vec_vectors(pipeline, monkeypatch):
    service, repository, embedders = pipeline
    service.train_word2vec()
    word2vec = embedders[settings.VEC_W2V]
    monkeypatch.setattr(word2vec, "embed_documents",
                        lambda chunks: [None for _ in chunks])

    result = service.ingest()

    assert result["points_saved"] > 0
    point = repository.client.scroll(
        repository.collection_name, limit=1, with_vectors=True
    )[0][0]
    assert set(point.vector) == {settings.VEC_SENTENCE}

    query = embedders[settings.VEC_SENTENCE].embed_query("galáxia estrelas universo")
    hits = repository.search(query, using=settings.VEC_SENTENCE, exact=True)
    assert hits


@pytest.mark.parametrize("using", ["sentence", "w2v_avg"])
@pytest.mark.parametrize("exact", [True, False])
def test_search_finds_the_matching_topic_with_each_vector_and_mode(pipeline, using, exact):
    service, repository, embedders = pipeline
    service.train_word2vec()
    service.ingest()

    query = embedders[using].embed_query("estrelas planetas galáxia universo")
    hits = repository.search(query, using=using, limit=3, exact=exact)

    assert hits
    assert hits[0].payload["source_document_id"].startswith("astronomia")
    assert hits[0].payload["source"] == "org/dataset"


def test_rows_sharing_the_same_id_remain_distinct_documents(pipeline, monkeypatch):
    service, repository, _ = pipeline
    rows = [{"id": "repetido", "text": (text + " ") * 8} for text in TOPICS.values()]
    monkeypatch.setattr(f"{LOADER_MODULE}.load_dataset",
                        lambda name, split=None, streaming=None: iter(list(rows)))
    service.train_word2vec()

    result = service.ingest()

    assert result["points_saved"] == 3
    assert repository.client.count(repository.collection_name).count == 3
    points, _ = repository.client.scroll(
        repository.collection_name, limit=10, with_payload=True
    )
    assert {point.payload["document_id"] for point in points} == {
        "row:0", "row:1", "row:2"
    }