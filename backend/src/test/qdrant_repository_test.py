from unittest.mock import Mock

from src.repositories.qdrant_repository import QdrantRepository


def test_create_collections_builds_named_vectors():
    client = Mock()
    client.collection_exists.return_value = False
    repository = QdrantRepository(client)

    assert repository.create_collections({"sentence": 768, "w2v_avg": 300}) is True

    config = client.create_collection.call_args.kwargs["vectors_config"]
    assert set(config) == {"sentence", "w2v_avg"}
    assert config["sentence"].size == 768
    assert config["w2v_avg"].size == 300


def test_search_uses_named_vector_and_exact_flag():
    client = Mock()
    client.query_points.return_value.points = []
    repository = QdrantRepository(client)

    repository.search([0.1, 0.2], using="sentence", limit=3, exact=True)

    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == "sentence"
    assert kwargs["limit"] == 3
    assert kwargs["search_params"].exact is True