import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config.settings import settings
from src.model.Document import Document
from src.services.rag.ingestion_services import IngestionService
from src.services.rag.word2vec_services import Word2VecService
from src.services.spliter.markdown_services import MarkdownService
from src.services.spliter.spliter_services import SpliterService


class FakeLoader:
    def __init__(self, documents):
        self.documents = documents
        self.calls = []

    def load(self, max_documents=None):
        self.calls.append(max_documents)
        documents = self.documents[:max_documents] if max_documents else self.documents
        yield from documents


class FakeRepository:
    def __init__(self):
        self.created = None
        self.saved = []
        self.waited = 0

    def create_collections(self, vector_sizes):
        self.created = vector_sizes
        return True

    def save(self, points):
        self.saved.append(list(points))

    def wait_until_indexed(self):
        self.waited += 1
        return SimpleNamespace(status="green")


class FakeEmbedder:
    def __init__(self, vector):
        self.vector = vector
        self.received = []

    def embed_documents(self, texts):
        self.received.extend(texts)
        return [self.vector for _ in texts]


def make_documents(n, **metadata):
    return [
        Document(id=f"doc-{i}", content=f"Conteúdo número {i} do documento.",
                 source="org/dataset", metadata=dict(metadata))
        for i in range(n)
    ]


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "W2V_MODEL_PATH", str(tmp_path / "w2v.kv"))
    monkeypatch.setattr(settings, "W2V_CORPUS_PATH", str(tmp_path / "corpus.txt"))
    monkeypatch.setattr(settings, "W2V_DIM", 8)

    def _build(documents, w2v_vector=(0.2, 0.2), model_loaded=True):
        sentence = FakeEmbedder([0.1, 0.1, 0.1])
        w2v = FakeEmbedder(list(w2v_vector) if w2v_vector is not None else None)
        w2v.kv = object() if model_loaded else None           # imita "modelo já carregado"

        repository = FakeRepository()
        loader = FakeLoader(documents)
        spliter = SpliterService({settings.VEC_SENTENCE: sentence, settings.VEC_W2V: w2v})
        service = IngestionService(loader, MarkdownService(), spliter, repository, w2v)
        return SimpleNamespace(service=service, repository=repository, loader=loader,
                               sentence=sentence, w2v=w2v)

    return _build


def all_points(env):
    return [point for batch in env.repository.saved for point in batch]


def test_ingest_creates_the_collection_with_both_named_vectors(build):
    env = build(make_documents(1))

    env.service.ingest()

    assert env.repository.created == {
        settings.VEC_SENTENCE: settings.SENT_DIM,
        settings.VEC_W2V: settings.W2V_DIM,
    }


def test_points_carry_named_vectors_and_project_payload(build):
    env = build(make_documents(1))

    env.service.ingest()

    (point,) = all_points(env)
    assert point.vector == {settings.VEC_SENTENCE: [0.1, 0.1, 0.1], settings.VEC_W2V: [0.2, 0.2]}
    assert point.payload["content"] == "Conteúdo número 0 do documento."
    assert point.payload["document_id"] == "doc-0"
    assert point.payload["source"] == "org/dataset"
    assert point.payload["chunk_index"] == 0


def test_dataset_columns_cannot_overwrite_project_payload_fields(build):
    env = build(make_documents(1, source="ignorado", document_id="ignorado", url="http://x"))

    env.service.ingest()

    (point,) = all_points(env)
    assert point.payload["source"] == "org/dataset"
    assert point.payload["document_id"] == "doc-0"
    assert point.payload["url"] == "http://x"            # colunas extras continuam no payload


def test_ingest_returns_totals_and_waits_for_the_index(build):
    env = build(make_documents(3))

    result = env.service.ingest()

    assert result["documents_processed"] == 3
    assert result["bytes_indexed"] == sum(
        len(document.content.encode("utf-8")) for document in make_documents(3)
    )
    assert result["points_saved"] == 3
    assert result["collection_status"] == "green"
    assert env.repository.waited == 1


def test_points_are_saved_in_batches(build):
    env = build(make_documents(5))
    env.service.BATCH_SIZE = 2

    result = env.service.ingest()

    assert [len(batch) for batch in env.repository.saved] == [2, 2, 1]
    assert result["points_saved"] == 5


def test_max_documents_is_forwarded_to_the_loader(build):
    env = build(make_documents(5))

    result = env.service.ingest(max_documents=2)

    assert env.loader.calls == [2]
    assert result["documents_processed"] == 2


def test_start_doc_skips_documents_without_computing_embeddings(build):
    env = build(make_documents(3))

    result = env.service.ingest(start_doc=2)

    assert [p.payload["document_id"] for p in all_points(env)] == ["doc-2"]
    assert result["documents_processed"] == 1
    assert result["bytes_indexed"] == len(make_documents(3)[2].content.encode("utf-8"))
    assert len(env.sentence.received) == 1                # os pulados não geraram embedding


def test_chunk_ids_are_stable_across_runs(build):
    first, second = build(make_documents(2)), build(make_documents(2))

    first.service.ingest()
    second.service.ingest()

    assert [p.id for p in all_points(first)] == [p.id for p in all_points(second)]
    assert len({p.id for p in all_points(first)}) == 2


def test_chunks_without_a_w2v_vector_keep_the_sentence_vector(build):
    env = build(make_documents(2), w2v_vector=None)

    result = env.service.ingest()

    points = all_points(env)
    assert result["points_saved"] == 2
    assert len(points) == 2
    assert all(point.vector == {settings.VEC_SENTENCE: [0.1, 0.1, 0.1]}
               for point in points)


def test_ingest_trains_word2vec_when_the_model_is_missing(build, monkeypatch):
    env = build(make_documents(1), model_loaded=False)
    train = Mock()
    monkeypatch.setattr(env.service, "train_word2vec", train)

    result = env.service.ingest(max_documents=1)

    train.assert_called_once_with(max_documents=1)
    assert env.repository.created == {
        settings.VEC_SENTENCE: settings.SENT_DIM,
        settings.VEC_W2V: settings.W2V_DIM,
    }
    assert result["documents_processed"] == 1


def test_build_w2v_corpus_writes_one_tokenized_paragraph_per_line(build):
    document = Document(
        id="d", source="org/dataset", metadata={},
        content="Fotossíntese converte LUZ em energia.\n\nab cd\n\nSegundo parágrafo longo aqui.",
    )
    env = build([document])

    stats = env.service.build_w2v_corpus()

    with open(settings.W2V_CORPUS_PATH, encoding="utf-8") as corpus:
        lines = corpus.read().splitlines()
    assert lines == ["fotossíntese converte luz em energia", "segundo parágrafo longo aqui"]
    assert stats["documents"] == 1
    assert stats["bytes_loaded"] == len(document.content.encode("utf-8"))
    assert stats["lines"] == 2
    assert stats["tokens"] == 9


def test_train_word2vec_builds_the_corpus_trains_and_reports_vocabulary(build):
    sentences = ["gato come peixe fresco", "cachorro come osso grande"] * 30
    documents = [Document(id=f"d{i}", content=text, source="org/dataset", metadata={})
                 for i, text in enumerate(sentences)]
    env = build(documents)
    real_w2v = Word2VecService()
    env.service.word2vec_service = real_w2v

    result = env.service.train_word2vec(max_documents=60)

    assert env.loader.calls == [60]
    assert result["documents"] == 60
    assert result["vocab_size"] == len(real_w2v.kv.key_to_index) > 0
    assert os.path.exists(result["model_path"])
    assert real_w2v.embed_query("gato peixe") is not None


def test_train_word2vec_explains_when_the_corpus_is_too_small(build):
    documents = [Document(id="d0", content="Um texto curto demais para treinar.",
                          source="org/dataset", metadata={})]
    env = build(documents)
    env.service.word2vec_service = Word2VecService()

    with pytest.raises(RuntimeError, match="min_count"):
        env.service.train_word2vec()