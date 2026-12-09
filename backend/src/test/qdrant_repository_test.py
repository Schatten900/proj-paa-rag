from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client import models

from src.config.settings import settings
from src.repositories.qdrant_repository import QdrantRepository


def make_repository(collection_exists: bool = False):
    client = Mock()
    client.collection_exists.return_value = collection_exists
    return QdrantRepository(client), client


def test_create_collections_builds_named_vectors_with_cosine_and_hnsw():
    repository, client = make_repository(collection_exists=False)

    created = repository.create_collections({"sentence": 768, "w2v_avg": 300})

    assert created is True
    config = client.create_collection.call_args.kwargs["vectors_config"]
    assert set(config) == {"sentence", "w2v_avg"}
    assert config["sentence"].size == 768
    assert config["w2v_avg"].size == 300
    for params in config.values():
        assert params.distance == models.Distance.COSINE
        assert params.hnsw_config.m == settings.HNSW_M
        assert params.hnsw_config.ef_construct == settings.HNSW_EF_CONSTRUCT


def test_create_collections_does_nothing_when_collection_exists():
    repository, client = make_repository(collection_exists=True)

    assert repository.create_collections({"sentence": 768}) is False
    client.create_collection.assert_not_called()


def test_search_uses_named_vector_and_exact_flag():
    repository, client = make_repository()
    client.query_points.return_value.points = ["p1", "p2"]

    result = repository.search([0.1, 0.2], using="sentence", limit=3, exact=True)

    assert result == ["p1", "p2"]
    kwargs = client.query_points.call_args.kwargs
    assert kwargs["using"] == "sentence"
    assert kwargs["limit"] == 3
    assert kwargs["query"] == [0.1, 0.2]
    assert kwargs["search_params"].exact is True
    assert kwargs["with_payload"] is True


def test_search_defaults_to_approximate_hnsw_and_forwards_hnsw_ef():
    repository, client = make_repository()
    client.query_points.return_value.points = []

    repository.search([0.1], using="w2v_avg", hnsw_ef=64, with_payload=False)

    kwargs = client.query_points.call_args.kwargs
    assert kwargs["search_params"].exact is False
    assert kwargs["search_params"].hnsw_ef == 64
    assert kwargs["with_payload"] is False


def test_save_upserts_points_without_waiting_by_default():
    repository, client = make_repository()
    points = [SimpleNamespace(id="p1")]

    repository.save(points)

    client.upsert.assert_called_once_with(
        collection_name=repository.collection_name,
        points=points,
        wait=False,
    )


def test_save_retries_after_a_qdrant_timeout(monkeypatch):
    from qdrant_client.http.exceptions import ResponseHandlingException

    repository, client = make_repository()
    calls = {"count": 0}

    def upsert(**kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise ResponseHandlingException("timed out")

    client.upsert.side_effect = upsert
    monkeypatch.setattr(
        "src.repositories.qdrant_repository.time.sleep", lambda _seconds: None
    )

    repository.save([SimpleNamespace(id="p1")])

    assert calls["count"] == 3


def test_is_empty_when_collection_does_not_exist():
    repository, client = make_repository(collection_exists=False)

    assert repository.is_empty() is True
    client.count.assert_not_called()


@pytest.mark.parametrize("count, expected", [(0, True), (10, False)])
def test_is_empty_uses_point_count(count, expected):
    repository, client = make_repository(collection_exists=True)
    client.count.return_value = SimpleNamespace(count=count)

    assert repository.is_empty() is expected


def test_wait_until_indexed_returns_when_status_is_green():
    repository, client = make_repository()
    info = SimpleNamespace(status=models.CollectionStatus.GREEN)
    client.get_collection.return_value = info

    assert repository.wait_until_indexed(timeout=1, poll=0.01) is info


def test_wait_until_indexed_raises_on_timeout():
    repository, client = make_repository()
    client.get_collection.return_value = SimpleNamespace(
        status=models.CollectionStatus.YELLOW)

    with pytest.raises(TimeoutError):
        repository.wait_until_indexed(timeout=0.05, poll=0.01)