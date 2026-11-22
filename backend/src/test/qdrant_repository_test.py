from types import SimpleNamespace
from unittest.mock import Mock

from src.repositories.qdrant_repository import QdrantRepository


def test_save_creates_collection_with_embedding_dimension_before_upsert():
    client = Mock()
    client.collection_exists.return_value = False
    repository = QdrantRepository(client)
    points = [SimpleNamespace(vector=[0.1, 0.2, 0.3], id="point-1")]

    repository.save(points)

    client.create_collection.assert_called_once()
    create_call = client.create_collection.call_args
    assert create_call.kwargs["vectors_config"].size == 3
    assert [operation[0] for operation in client.mock_calls] == [
        "collection_exists",
        "create_collection",
        "upsert",
    ]
    client.upsert.assert_called_once_with(
        collection_name=repository.collection_name,
        points=points,
    )