from typing import Protocol

from ...config.settings import settings
from ...repositories.qdrant_repository import QdrantRepository
from ..rag.ingestion_services import IngestionService


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float] | None: ...


class QueryEmbeddingError(ValueError):
    """A consulta não pode ser representada pelo vetor selecionado."""


class RagService:
    def __init__(
        self,
        embedders: dict[str, QueryEmbedder],
        ingestion_service: IngestionService,
        qdrant_repository: QdrantRepository,
    ):
        self.embedders = embedders
        self.ingestion_service = ingestion_service
        self.qdrant_repository = qdrant_repository

    def retrieve(
        self,
        query: str,
        using: str = settings.VEC_SENTENCE,
        limit: int = 3,
        exact: bool = False,
        hnsw_ef: int | None = None,
    ):
        embedder = self.embedders.get(using)
        if embedder is None:
            raise ValueError(f"Vetor de busca não suportado: {using}")

        # Caso o banco vetorial esteja vazio, popule o banco
        if self.qdrant_repository.is_empty():
            self.ingestion_service.ingest()

        query_vector = embedder.embed_query(query)
        if query_vector is None:
            if using == settings.VEC_W2V:
                raise QueryEmbeddingError(
                    "O Word2Vec não reconhece palavras desta pergunta no vocabulário "
                    "treinado. Isso pode ocorrer quando a pergunta está em outro idioma "
                    "ou o corpus é pequeno. Selecione Sentence embeddings ou treine o "
                    "Word2Vec com mais documentos no mesmo idioma."
                )
            raise QueryEmbeddingError(
                "O modelo selecionado não conseguiu gerar um vetor para a consulta."
            )

        # Recupera documentos usando o mesmo vetor usado para indexá-los.
        return self.qdrant_repository.search(
            query_vector=query_vector,
            using=using,
            limit=limit,
            exact=exact,
            hnsw_ef=hnsw_ef,
        )