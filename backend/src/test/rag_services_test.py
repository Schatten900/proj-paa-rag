from unittest.mock import Mock

import pytest

from src.config.settings import settings
from src.services.rag.rag_services import QueryEmbeddingError, RagService


def make_service():
    sentence_embedder = Mock()
    sentence_embedder.embed_query.return_value = [0.1, 0.2]
    word2vec_embedder = Mock()
    word2vec_embedder.embed_query.return_value = [0.3, 0.4]

    ingestion_service = Mock()
    qdrant_repository = Mock()
    qdrant_repository.is_empty.return_value = False

    service = RagService(
        {
            settings.VEC_SENTENCE: sentence_embedder,
            settings.VEC_W2V: word2vec_embedder,
        },
        ingestion_service,
        qdrant_repository,
    )
    return service, sentence_embedder, word2vec_embedder, qdrant_repository


def test_retrieve_defaults_to_sentence_query_embedding():
    service, sentence_embedder, _, repository = make_service()

    service.retrieve("pergunta")

    sentence_embedder.embed_query.assert_called_once_with("pergunta")
    repository.search.assert_called_once_with(
        query_vector=[0.1, 0.2],
        using=settings.VEC_SENTENCE,
        limit=3,
        exact=False,
        hnsw_ef=None,
    )


def test_retrieve_uses_embedder_for_selected_named_vector():
    service, _, word2vec_embedder, repository = make_service()

    service.retrieve(
        "pergunta",
        using=settings.VEC_W2V,
        limit=5,
        hnsw_ef=64,
    )

    word2vec_embedder.embed_query.assert_called_once_with("pergunta")
    repository.search.assert_called_once_with(
        query_vector=[0.3, 0.4],
        using=settings.VEC_W2V,
        limit=5,
        exact=False,
        hnsw_ef=64,
    )


def test_retrieve_rejects_unknown_vector():
    service, _, _, repository = make_service()

    with pytest.raises(ValueError, match="não suportado"):
        service.retrieve("pergunta", using="unknown")

    repository.search.assert_not_called()


def test_retrieve_rejects_query_without_embedding():
    service, _, word2vec_embedder, repository = make_service()
    word2vec_embedder.embed_query.return_value = None

    with pytest.raises(QueryEmbeddingError, match="Word2Vec não reconhece palavras"):
        service.retrieve("pergunta", using=settings.VEC_W2V)

    repository.search.assert_not_called()
