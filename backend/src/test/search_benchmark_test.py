import json
from types import SimpleNamespace

import pytest
from src.config.settings import settings
from src.search_benchmark import (
    BenchmarkQuery,
    load_queries,
    retrieval_metrics,
    run_benchmark,
)


def test_load_queries_preserves_ids_and_ragas_reference(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text(json.dumps({
        "case_id": "sci-01",
        "category": "biologia",
        "query": "Pergunta de teste?",
        "relevant_document_ids": ["doc-1"],
        "reference": "Resposta de referência.",
    }) + "\n", encoding="utf-8")

    (query,) = load_queries(path)

    assert query.case_id == "sci-01"
    assert query.category == "biologia"
    assert query.relevant_document_ids == {"doc-1"}
    assert query.reference == "Resposta de referência."


def test_load_queries_rejects_unannotated_candidates(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text(json.dumps({
        "query": "Pergunta de teste?",
        "relevant_document_ids": [],
        "reference": "",
    }) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="relevant_document_ids"):
        load_queries(path)


def test_retrieval_metrics_deduplicate_documents_and_measure_ranking():
    metrics = retrieval_metrics(
        ["doc-a", "doc-a", "doc-b"],
        {"doc-b", "doc-c"},
        limit=3,
    )

    assert metrics == {
        "precision_at_3": 1 / 3,
        "recall_at_3": 1 / 2,
        "mrr_at_3": 1 / 2,
    }


def test_run_benchmark_compares_exact_and_hnsw_against_relevance_labels():
    class Embedder:
        def embed_query(self, query):
            return [0.1, 0.2]

    class Repository:
        def __init__(self):
            self.calls = []

        def search_grouped(self, **kwargs):
            self.calls.append(kwargs)
            ids = ["doc-a", "doc-b"] if kwargs["exact"] else ["doc-a"]
            return [
                SimpleNamespace(payload={"document_id": document_id})
                for document_id in ids
            ]

    repository = Repository()
    embedders = {
        settings.VEC_SENTENCE: Embedder(),
        settings.VEC_W2V: Embedder(),
    }

    report = run_benchmark(
        repository,
        embedders,
        [BenchmarkQuery("pergunta", {"doc-a", "doc-b"})],
        limit=2,
        repeats=1,
        hnsw_ef=32,
    )

    sentence_hnsw = next(
        row for row in report["per_query"]
        if row["using"] == settings.VEC_SENTENCE and row["mode"] == "hnsw"
    )
    assert sentence_hnsw["recall_at_2"] == 0.5
    assert sentence_hnsw["recall_vs_exact_at_2"] == 0.5
    assert any(not call["exact"] and call["hnsw_ef"] == 32
               for call in repository.calls)
    assert len(report["aggregate"]) == 4


def test_run_benchmark_uses_grouped_results_for_document_level_metrics():
    class Embedder:
        def embed_query(self, query):
            return [0.1, 0.2]

    class Repository:
        def search_grouped(self, **kwargs):
            ids = ["doc-a", "doc-b"] if kwargs["exact"] else ["doc-a", "doc-b"]
            return [
                SimpleNamespace(payload={"document_id": document_id})
                for document_id in ids
            ]

    report = run_benchmark(
        Repository(),
        {
            settings.VEC_SENTENCE: Embedder(),
            settings.VEC_W2V: Embedder(),
        },
        [BenchmarkQuery("pergunta", {"doc-a", "doc-b"})],
        limit=2,
        repeats=1,
    )

    sentence_exact = next(
        row for row in report["per_query"]
        if row["using"] == settings.VEC_SENTENCE and row["mode"] == "exact"
    )
    assert sentence_exact["recall_at_2"] == 1
    assert sentence_exact["precision_at_2"] == 1
