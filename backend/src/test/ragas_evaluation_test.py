import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.ragas_evaluation import collect_samples, evaluate_samples, select_cases
from src.search_benchmark import BenchmarkQuery
from src.services.llm.chat_services import ChatTrace


def test_select_cases_requires_references_only_for_selected_cases():
    cases = [
        BenchmarkQuery("pergunta 1", {"doc-1"}, case_id="case-1", reference="resposta"),
        BenchmarkQuery("pergunta 2", {"doc-2"}, case_id="case-2"),
    ]

    assert select_cases(cases, max_cases=1) == cases[:1]
    with pytest.raises(ValueError, match="case-2"):
        select_cases(cases, max_cases=2)


def test_collect_samples_preserves_trace_and_uses_search_options():
    chat_service = Mock()
    chat_service.chat_with_trace.return_value = ChatTrace(
        question="pergunta",
        answer="resposta",
        contexts=["trecho de contexto"],
        sources=[{"document_id": "doc-1"}],
        confidence=80,
        origin=["doc-1"],
    )
    query = BenchmarkQuery(
        "pergunta",
        {"doc-1"},
        case_id="case-1",
        category="biologia",
        reference="referência",
    )

    samples = collect_samples(
        chat_service,
        [query],
        using="sentence",
        limit=5,
        exact=False,
        hnsw_ef=64,
    )

    chat_service.chat_with_trace.assert_called_once_with(
        "pergunta",
        using="sentence",
        limit=5,
        exact=False,
        hnsw_ef=64,
    )
    assert samples[0]["case_id"] == "case-1"
    assert samples[0]["retrieved_contexts"] == ["trecho de contexto"]
    assert samples[0]["reference"] == "referência"
    assert samples[0]["sources"] == [{"document_id": "doc-1"}]
    assert samples[0]["end_to_end_latency_ms"] >= 0


def test_collect_samples_stops_when_no_context_is_retrieved():
    chat_service = Mock()
    chat_service.chat_with_trace.return_value = ChatTrace(
        question="pergunta",
        answer="resposta",
        contexts=[],
        sources=[],
        confidence=0,
        origin=[],
    )

    with pytest.raises(RuntimeError, match="não recuperou contexto"):
        collect_samples(
            chat_service,
            [BenchmarkQuery("pergunta", {"doc-1"}, reference="referência")],
            using="sentence",
            limit=5,
            exact=True,
            hnsw_ef=64,
        )


def test_collect_samples_does_not_pass_hnsw_ef_for_exact_search():
    chat_service = Mock()
    chat_service.chat_with_trace.return_value = ChatTrace(
        question="pergunta",
        answer="resposta",
        contexts=["trecho de contexto"],
        sources=[],
        confidence=0,
        origin=[],
    )

    collect_samples(
        chat_service,
        [BenchmarkQuery("pergunta", {"doc-1"}, reference="referência")],
        using="sentence",
        limit=5,
        exact=True,
        hnsw_ef=64,
    )

    assert chat_service.chat_with_trace.call_args.kwargs["hnsw_ef"] is None


def test_evaluate_samples_uses_local_openai_compatible_client(monkeypatch):
    import openai
    import ragas
    import ragas.llms
    import ragas.metrics.collections

    calls = {}

    class Client:
        def __init__(self, **kwargs):
            calls["client"] = kwargs

        def close(self):
            calls["closed"] = True

    class EvaluationDataset:
        @classmethod
        def from_list(cls, rows):
            calls["rows"] = rows
            return rows

    monkeypatch.setattr(openai, "OpenAI", Client)
    monkeypatch.setattr(ragas, "EvaluationDataset", EvaluationDataset)
    monkeypatch.setattr(ragas.llms, "llm_factory", lambda *args, **kwargs: "local-llm")
    monkeypatch.setattr(
        ragas.metrics.collections,
        "ContextRecall",
        lambda **kwargs: ("context_recall", kwargs["llm"]),
    )
    monkeypatch.setattr(
        ragas.metrics.collections,
        "Faithfulness",
        lambda **kwargs: ("faithfulness", kwargs["llm"]),
    )
    monkeypatch.setattr(
        ragas.metrics.collections,
        "FactualCorrectness",
        lambda **kwargs: ("factual_correctness", kwargs["llm"]),
    )

    def fake_evaluate(**kwargs):
        calls["evaluation"] = kwargs
        return SimpleNamespace(scores=[{
            "context_recall": 0.75,
            "faithfulness": 1.0,
            "factual_correctness": 0.5,
        }])

    monkeypatch.setattr(ragas, "evaluate", fake_evaluate)
    samples = [{
        "user_input": "pergunta",
        "retrieved_contexts": ["contexto"],
        "response": "resposta",
        "reference": "referência",
    }]

    score_rows, mean_scores = evaluate_samples(
        samples,
        ollama_url="http://ollama:11434/",
        evaluator_model="qwen2.5:3b",
    )

    assert calls["client"]["base_url"] == "http://ollama:11434/v1"
    assert calls["client"]["api_key"] == "ollama"
    assert calls["closed"] is True
    assert calls["rows"] == samples
    assert calls["evaluation"]["raise_exceptions"] is True
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert score_rows[0]["faithfulness"] == 1.0
    assert mean_scores == {
        "context_recall": 0.75,
        "faithfulness": 1.0,
        "factual_correctness": 0.5,
    }
