import argparse
import json
import math
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient

from .config.settings import settings
from .repositories.qdrant_repository import QdrantRepository
from .services.rag.embedding_services import EmbeddingService
from .services.rag.word2vec_services import Word2VecService


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float] | None: ...


@dataclass(frozen=True)
class BenchmarkQuery:
    query: str
    relevant_document_ids: set[str]
    case_id: str | None = None
    category: str | None = None
    reference: str | None = None


def load_queries(path: Path) -> list[BenchmarkQuery]:
    queries = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue

        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: JSON inválido: {exc.msg}") from exc

        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: cada linha deve ser um objeto JSON")

        query = row.get("query")
        relevant_ids = row.get("relevant_document_ids")
        case_id = row.get("case_id")
        category = row.get("category")
        reference = row.get("reference")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{path}:{line_number}: 'query' deve ser uma string não vazia")
        for field, value in (("case_id", case_id), ("category", category)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{path}:{line_number}: '{field}' deve ser uma string não vazia")
        if reference is not None and not isinstance(reference, str):
            raise ValueError(f"{path}:{line_number}: 'reference' deve ser uma string")
        if (
            not isinstance(relevant_ids, list)
            or not relevant_ids
            or any(not isinstance(document_id, str) or not document_id.strip()
                   for document_id in relevant_ids)
        ):
            raise ValueError(
                f"{path}:{line_number}: 'relevant_document_ids' deve conter IDs não vazios"
            )

        normalized_reference = (
            reference.strip() if isinstance(reference, str) and reference.strip() else None
        )
        queries.append(BenchmarkQuery(
            query=query.strip(),
            relevant_document_ids={document_id.strip() for document_id in relevant_ids},
            case_id=case_id.strip() if case_id else None,
            category=category.strip() if category else None,
            reference=normalized_reference,
        ))

    if not queries:
        raise ValueError(f"{path}: nenhum caso de avaliação foi encontrado")
    return queries


def document_ids(points, limit: int) -> list[str]:
    ids = []
    for point in points:
        payload = point.payload or {}
        document_id = payload.get("document_id")
        if document_id is not None:
            ids.append(str(document_id))
    return list(dict.fromkeys(ids))[:limit]


def retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    limit: int,
) -> dict[str, float]:
    unique_ids = list(dict.fromkeys(retrieved_ids))[:limit]
    relevant_ranks = [
        rank
        for rank, document_id in enumerate(unique_ids, 1)
        if document_id in relevant_ids
    ]
    relevant_retrieved = len(relevant_ranks)
    return {
        f"precision_at_{limit}": relevant_retrieved / limit,
        f"recall_at_{limit}": relevant_retrieved / len(relevant_ids),
        f"mrr_at_{limit}": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
    }


def _percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def _aggregate(records: list[dict], limit: int) -> list[dict]:
    summaries = []
    for using in (settings.VEC_SENTENCE, settings.VEC_W2V):
        for mode in ("exact", "hnsw"):
            group = [
                row for row in records
                if row["using"] == using and row["mode"] == mode
            ]
            search_times = [
                row["search_median_ms"] for row in group
                if row["search_median_ms"] is not None
            ]
            embedding_times = [row["embedding_ms"] for row in group]
            summary = {
                "using": using,
                "mode": mode,
                "queries": len(group),
                "queries_without_embedding": sum(row["status"] != "ok" for row in group),
                f"mean_precision_at_{limit}": statistics.fmean(
                    row[f"precision_at_{limit}"] for row in group
                ),
                f"mean_recall_at_{limit}": statistics.fmean(
                    row[f"recall_at_{limit}"] for row in group
                ),
                f"mean_mrr_at_{limit}": statistics.fmean(
                    row[f"mrr_at_{limit}"] for row in group
                ),
                "mean_embedding_ms": statistics.fmean(embedding_times),
                "median_search_ms": statistics.median(search_times) if search_times else None,
                "p95_search_ms": _percentile_95(search_times),
            }
            if mode == "hnsw":
                exact_recalls = [
                    row[f"recall_vs_exact_at_{limit}"] for row in group
                    if row[f"recall_vs_exact_at_{limit}"] is not None
                ]
                summary[f"mean_recall_vs_exact_at_{limit}"] = (
                    statistics.fmean(exact_recalls) if exact_recalls else None
                )
            summaries.append(summary)
    return summaries


def run_benchmark(
    repository: QdrantRepository,
    embedders: dict[str, QueryEmbedder],
    queries: list[BenchmarkQuery],
    limit: int = 5,
    repeats: int = 5,
    hnsw_ef: int = 64,
) -> dict:
    if limit < 1 or repeats < 1 or hnsw_ef < 1:
        raise ValueError("limit, repeats e hnsw_ef devem ser inteiros positivos")

    for using in (settings.VEC_SENTENCE, settings.VEC_W2V):
        embedders[using].embed_query(queries[0].query)

    records = []
    for query_index, case in enumerate(queries):
        for using in (settings.VEC_SENTENCE, settings.VEC_W2V):
            started = time.perf_counter()
            query_vector = embedders[using].embed_query(case.query)
            embedding_ms = (time.perf_counter() - started) * 1000
            exact_ids: list[str] = []

            for mode, exact in (("exact", True), ("hnsw", False)):
                metrics = retrieval_metrics([], case.relevant_document_ids, limit)
                search_times = []
                retrieved_ids = []
                status = "ok" if query_vector is not None else "no_query_embedding"

                if query_vector is not None:
                    search_options = {
                        "query_vector": query_vector,
                        "using": using,
                        "limit": limit,
                        "exact": exact,
                        "hnsw_ef": None if exact else hnsw_ef,
                    }
                    repository.search_grouped(**search_options)
                    for _ in range(repeats):
                        started = time.perf_counter()
                        points = repository.search_grouped(**search_options)
                        search_times.append((time.perf_counter() - started) * 1000)

                    retrieved_ids = document_ids(points, limit)
                    metrics = retrieval_metrics(
                        retrieved_ids, case.relevant_document_ids, limit
                    )

                record = {
                    "query_index": query_index,
                    "case_id": case.case_id,
                    "category": case.category,
                    "query": case.query,
                    "using": using,
                    "mode": mode,
                    "status": status,
                    "embedding_ms": round(embedding_ms, 3),
                    "search_median_ms": (
                        round(statistics.median(search_times), 3) if search_times else None
                    ),
                    "search_p95_ms": (
                        round(_percentile_95(search_times), 3) if search_times else None
                    ),
                    **metrics,
                }

                if mode == "exact":
                    exact_ids = retrieved_ids
                else:
                    exact_relevant = len(set(exact_ids))
                    record[f"recall_vs_exact_at_{limit}"] = (
                        len(set(retrieved_ids) & set(exact_ids)) / exact_relevant
                        if exact_relevant
                        else None
                    )
                records.append(record)

    return {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "collection": settings.QDRANT_COLLECTION,
            "distance": "cosine",
            "embedding_model": settings.OLLAMA_EMBEDDING_MODEL,
            "vector_dimensions": {
                settings.VEC_SENTENCE: settings.SENT_DIM,
                settings.VEC_W2V: settings.W2V_DIM,
            },
            "limit": limit,
            "repeats": repeats,
            "warmup_embedding_calls_per_model": 1,
            "warmup_searches_per_query_and_mode": 1,
            "hnsw_ef": hnsw_ef,
            "hnsw_m": settings.HNSW_M,
            "hnsw_ef_construct": settings.HNSW_EF_CONSTRUCT,
            "quality_metrics": "document-level; missing query embeddings count as zero",
            "complexity_notes": {
                "cosine_exact": "O(N*d) per query; one cosine score costs O(d)",
                "hnsw": "approximate graph search; work depends on graph and ef parameters",
                "word2vec_average": "O(T*d) to average T known tokens",
                "sentence_embedding": "model inference cost depends on text length and hardware",
            },
        },
        "aggregate": _aggregate(records, limit),
        "per_query": records,
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("deve ser um inteiro positivo")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara buscas exatas por cosseno e HNSW no Qdrant."
    )
    parser.add_argument("--queries", required=True, type=Path, help="arquivo JSONL de consultas rotuladas")
    parser.add_argument("--output", required=True, type=Path, help="caminho do relatório JSON")
    parser.add_argument("--limit", type=_positive_int, default=5)
    parser.add_argument("--repeats", type=_positive_int, default=5)
    parser.add_argument("--hnsw-ef", type=_positive_int, default=64)
    args = parser.parse_args()

    queries = load_queries(args.queries)
    client = QdrantClient(url=settings.QDRANT_URL)
    repository = QdrantRepository(client)
    try:
        if repository.is_empty():
            raise RuntimeError(
                "A coleção Qdrant está ausente ou vazia; treine o Word2Vec e indexe os documentos."
            )
        if not Path(settings.W2V_MODEL_PATH).is_file():
            raise RuntimeError(
                f"Modelo Word2Vec não encontrado em {settings.W2V_MODEL_PATH}; "
                "treine-o antes de executar o benchmark."
            )

        embedders = {
            settings.VEC_SENTENCE: EmbeddingService(),
            settings.VEC_W2V: Word2VecService(),
        }
        report = run_benchmark(
            repository,
            embedders,
            queries,
            limit=args.limit,
            repeats=args.repeats,
            hnsw_ef=args.hnsw_ef,
        )
        report["metadata"]["query_count"] = len(queries)
        report["metadata"]["points_count"] = client.count(
            collection_name=settings.QDRANT_COLLECTION,
            exact=True,
        ).count
    finally:
        client.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Relatório salvo em {args.output}")
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
