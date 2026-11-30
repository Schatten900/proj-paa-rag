import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from .config.settings import settings
from .search_benchmark import BenchmarkQuery, load_queries
from .services.llm.chat_services import ChatService, ChatTrace


def select_cases(
    queries: list[BenchmarkQuery],
    max_cases: int,
) -> list[BenchmarkQuery]:
    if max_cases < 1:
        raise ValueError("max_cases deve ser um inteiro positivo")

    cases = queries[:max_cases]
    missing_references = [
        query.case_id or f"linha {index}"
        for index, query in enumerate(cases, 1)
        if not query.reference
    ]
    if missing_references:
        raise ValueError(
            "Preencha 'reference' com respostas conferidas no corpus para os casos: "
            + ", ".join(missing_references)
        )
    return cases


def collect_samples(
    chat_service: ChatService,
    cases: list[BenchmarkQuery],
    *,
    using: str,
    limit: int,
    exact: bool,
    hnsw_ef: int,
) -> list[dict[str, Any]]:
    samples = []
    for query in cases:
        started = time.perf_counter()
        trace: ChatTrace = chat_service.chat_with_trace(
            query.query,
            using=using,
            limit=limit,
            exact=exact,
            hnsw_ef=None if exact else hnsw_ef,
        )
        if not trace.contexts:
            raise RuntimeError(
                f"O caso {query.case_id or query.query!r} não recuperou contexto; "
                "a avaliação foi interrompida."
            )
        if not trace.answer.strip():
            raise RuntimeError(
                f"O caso {query.case_id or query.query!r} retornou resposta vazia."
            )

        samples.append({
            "case_id": query.case_id,
            "category": query.category,
            **trace.to_ragas_record(reference=query.reference),
            "sources": trace.sources,
            "end_to_end_latency_ms": round((time.perf_counter() - started) * 1000, 3),
        })
    return samples


def evaluate_samples(
    samples: list[dict[str, Any]],
    *,
    ollama_url: str,
    evaluator_model: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if not samples:
        raise ValueError("Não há casos para avaliar.")

    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from openai import OpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness, FactualCorrectness

    client = OpenAI(
        api_key="ollama",
        base_url=f"{ollama_url.rstrip('/')}/v1",
        max_retries=0,
    )
    try:
        evaluator_llm = llm_factory(
            evaluator_model,
            client=client,
            temperature=0,
        )
        dataset_rows = [
            {
                "user_input": sample["user_input"],
                "retrieved_contexts": sample["retrieved_contexts"],
                "response": sample["response"],
                "reference": sample["reference"],
            }
            for sample in samples
        ]
        result = evaluate(
            dataset=EvaluationDataset.from_list(dataset_rows),
            metrics=[
                ContextRecall(llm=evaluator_llm),
                Faithfulness(llm=evaluator_llm),
                FactualCorrectness(llm=evaluator_llm),
            ],
            llm=evaluator_llm,
            raise_exceptions=True,
        )
    finally:
        client.close()

    score_rows = result.scores
    if not score_rows:
        raise RuntimeError("RAGAS não retornou métricas para os casos avaliados.")
    if len(score_rows) != len(samples):
        raise RuntimeError(
            f"RAGAS retornou {len(score_rows)} resultados para {len(samples)} casos."
        )

    metric_names = ("context_recall", "faithfulness", "factual_correctness")
    means = {}
    for name in metric_names:
        if any(name not in row for row in score_rows):
            raise RuntimeError(f"RAGAS não retornou a métrica esperada '{name}'.")
        values = [float(row[name]) for row in score_rows]
        if any(not math.isfinite(value) for value in values):
            raise RuntimeError(f"RAGAS retornou notas inválidas para '{name}'.")
        means[name] = math.fsum(values) / len(values)
    return score_rows, means


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("deve ser um inteiro positivo")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa uma avaliação RAGAS curta usando o Ollama local."
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path("src/evaluation_queries.jsonl"),
        help="JSONL anotado com IDs relevantes e referências revisadas",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ragas_evaluation.json"),
        help="caminho do relatório JSON",
    )
    parser.add_argument(
        "--using",
        choices=(settings.VEC_SENTENCE, settings.VEC_W2V),
        default=settings.VEC_SENTENCE,
    )
    parser.add_argument("--limit", type=_positive_int, default=5)
    parser.add_argument("--hnsw-ef", type=_positive_int, default=64)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument(
        "--max-cases",
        type=_positive_int,
        default=6,
        help="avalia no máximo os primeiros N casos, para limitar o tempo",
    )
    args = parser.parse_args()

    cases = select_cases(load_queries(args.queries), args.max_cases)
    from . import main as application

    try:
        repository = application.qdrant_repository
        if repository.is_empty():
            raise RuntimeError(
                "A coleção Qdrant está ausente ou vazia; avalie somente depois da indexação."
            )
        if args.using == settings.VEC_W2V and not Path(settings.W2V_MODEL_PATH).is_file():
            raise RuntimeError(
                f"Modelo Word2Vec não encontrado em {settings.W2V_MODEL_PATH}; "
                "treine-o antes da avaliação."
            )

        samples = collect_samples(
            application.chat_service,
            cases,
            using=args.using,
            limit=args.limit,
            exact=args.exact,
            hnsw_ef=args.hnsw_ef,
        )
        score_rows, mean_scores = evaluate_samples(
            samples,
            ollama_url=settings.OLLAMA_URL,
            evaluator_model=settings.RAGAS_EVALUATOR_MODEL,
        )
    finally:
        application.qdrant_client.close()
    report = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "collection": settings.QDRANT_COLLECTION,
            "using": args.using,
            "search_mode": "exact" if args.exact else "hnsw",
            "limit": args.limit,
            "hnsw_ef": None if args.exact else args.hnsw_ef,
            "generator_model": settings.OLLAMA_LLM_MODEL,
            "evaluator_model": settings.RAGAS_EVALUATOR_MODEL,
            "query_count": len(samples),
            "metrics": list(mean_scores),
        },
        "mean_scores": mean_scores,
        "mean_end_to_end_latency_ms": round(
            math.fsum(sample["end_to_end_latency_ms"] for sample in samples) / len(samples),
            3,
        ),
        "per_case_scores": score_rows,
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Relatório salvo em {args.output}")
    print(json.dumps(mean_scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
