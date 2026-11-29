import datetime
import os

import pytest

from src.config.settings import settings
from src.services.spliter.dataset_loader_service import DatasetLoaderService

LOADER_MODULE = "src.services.spliter.dataset_loader_service"


@pytest.fixture
def fake_hub(monkeypatch):
    """Substitui load_dataset por linhas em memória (nenhum acesso à rede)."""
    state = {"rows": [], "opened": 0, "kwargs": None}

    def fake_load_dataset(name, split=None, streaming=None, **kwargs):
        state["opened"] += 1
        state["kwargs"] = {"name": name, "split": split, "streaming": streaming}
        return iter(list(state["rows"]))      # um stream novo a cada abertura

    monkeypatch.setattr(f"{LOADER_MODULE}.load_dataset", fake_load_dataset)
    return state


def make_loader(**kwargs):
    return DatasetLoaderService(dataset_name="org/dataset", **kwargs)


def test_load_streams_the_configured_dataset_and_split(fake_hub):
    fake_hub["rows"] = [{"text": "alpha", "id": "a"}]

    docs = list(make_loader(split="validation").load())

    assert len(docs) == 1
    assert fake_hub["kwargs"] == {"name": "org/dataset", "split": "validation", "streaming": True}


def test_load_builds_documents_with_id_source_and_metadata(fake_hub):
    fake_hub["rows"] = [{"text": "conteúdo", "id": "doc-9", "url": "http://x", "score": 3.5}]

    (document,) = list(make_loader().load())

    assert document.id == "row:0"
    assert document.content == "conteúdo"
    assert document.source == "org/dataset"
    assert document.metadata == {
        "id": "doc-9",
        "url": "http://x",
        "score": 3.5,
        "source_document_id": "doc-9",
        "dataset_row_index": 0,
    }
    assert "text" not in document.metadata


def test_load_falls_back_to_row_position_when_there_is_no_id(fake_hub):
    fake_hub["rows"] = [{"text": ""}, {"text": "com texto"}]

    (document,) = list(make_loader().load())

    assert document.id == "row:1"
    assert document.metadata["source_document_id"] is None
    assert document.metadata["dataset_row_index"] == 1


def test_load_assigns_unique_internal_ids_when_source_ids_repeat(fake_hub):
    fake_hub["rows"] = [
        {"text": "primeiro documento", "id": "duplicado"},
        {"text": "segundo documento", "id": "duplicado"},
    ]

    documents = list(make_loader().load())

    assert [document.id for document in documents] == ["row:0", "row:1"]
    assert [document.metadata["source_document_id"] for document in documents] == [
        "duplicado", "duplicado"
    ]


def test_load_skips_empty_and_non_string_text(fake_hub):
    fake_hub["rows"] = [
        {"text": "   "}, {"text": None}, {"text": 123}, {"other": "x"}, {"text": "válido"},
    ]

    docs = list(make_loader().load())

    assert [d.content for d in docs] == ["válido"]


def test_load_uses_custom_text_column(fake_hub):
    fake_hub["rows"] = [{"body": "texto no outro campo", "text": "ignorado"}]

    (document,) = list(make_loader(text_column="body").load())

    assert document.content == "texto no outro campo"
    assert document.metadata["text"] == "ignorado"


def test_load_converts_metadata_to_json_safe_values(fake_hub):
    when = datetime.datetime(2024, 1, 2, 3, 4, 5)
    fake_hub["rows"] = [{"text": "x", "date": when, "tags": ["a", "b"], "nested": {"k": 1}, "none": None}]

    (document,) = list(make_loader().load())

    assert document.metadata["date"] == str(when)
    assert document.metadata["tags"] == "['a', 'b']"
    assert document.metadata["nested"] == "{'k': 1}"
    assert document.metadata["none"] is None


def test_max_documents_from_constructor_limits_the_stream(fake_hub):
    fake_hub["rows"] = [{"text": f"doc {i}"} for i in range(10)]

    assert len(list(make_loader(max_documents=3).load())) == 3


def test_max_documents_argument_overrides_the_constructor(fake_hub):
    fake_hub["rows"] = [{"text": f"doc {i}"} for i in range(10)]
    loader = make_loader(max_documents=1)

    assert len(list(loader.load())) == 1          # usa o construtor
    assert len(list(loader.load(4))) == 4         # sobrescreve
    assert len(list(loader.load(0))) == 10        # 0 = sem limite


def test_max_bytes_stops_before_exceeding_the_limit(fake_hub):
    fake_hub["rows"] = [{"text": "0123456789"} for _ in range(5)]      # 10 bytes cada

    docs = list(make_loader(max_bytes=25).load())

    assert len(docs) == 2


def test_max_bytes_counts_utf8_bytes_not_characters(fake_hub):
    fake_hub["rows"] = [{"text": "ééééé"}, {"text": "ééééé"}]            # 10 bytes cada

    assert len(list(make_loader(max_bytes=15).load())) == 1


def test_each_load_call_opens_a_new_stream(fake_hub):
    fake_hub["rows"] = [{"text": "a"}, {"text": "b"}]
    loader = make_loader()

    first = list(loader.load())
    second = list(loader.load())

    assert [d.content for d in first] == [d.content for d in second] == ["a", "b"]
    assert fake_hub["opened"] == 2


def test_inspect_reports_columns_and_a_truncated_sample(fake_hub):
    fake_hub["rows"] = [{"text": "t" * 500, "id": "x", "url": "http://x"}]

    info = make_loader().inspect()

    assert info["dataset"] == "org/dataset"
    assert info["columns"] == ["text", "id", "url"]
    assert info["text_column_found"] is True
    assert info["text_length"] == 500
    assert len(info["sample"]["text"]) == 200


def test_inspect_flags_a_missing_text_column(fake_hub):
    fake_hub["rows"] = [{"content": "o texto está em outra coluna"}]

    info = make_loader(text_column="text").inspect()

    assert info["text_column_found"] is False
    assert info["text_length"] is None
    assert info["columns"] == ["content"]


# ---------- Integração real (só roda com RUN_INTEGRATION=1) ----------

@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1",
                    reason="defina RUN_INTEGRATION=1 para acessar o Hugging Face")
def test_real_dataset_has_the_configured_text_column():
    loader = DatasetLoaderService(
        dataset_name=settings.HF_DATASET_NAME,
        split=settings.HF_DATASET_SPLIT,
        text_column=settings.HF_TEXT_COLUMN,
    )

    info = loader.inspect()

    assert info["text_column_found"], f"colunas disponíveis: {info['columns']}"