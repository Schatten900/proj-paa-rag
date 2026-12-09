import json

import pytest

from src.services.spliter.local_corpus_loader_service import LocalCorpusLoaderService


def write_corpus(tmp_path, records):
    path = tmp_path / "documents.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def make_loader(tmp_path, records, **kwargs):
    return LocalCorpusLoaderService(write_corpus(tmp_path, records), **kwargs)


def test_load_reads_documents_and_extracts_title(tmp_path):
    loader = make_loader(tmp_path, [{
        "id": "JUDa-0000001",
        "source_file": "JUDa.xml.gz",
        "meta": "<ns0:teiHeader><ns0:title>Recurso   de apelação</ns0:title></ns0:teiHeader>",
        "text": "texto do acórdão",
    }])

    (document,) = list(loader.load())

    assert document.id == "JUDa-0000001"
    assert document.content == "texto do acórdão"
    assert document.source == "carolina-c4ai/corpus-carolina:jud"
    assert document.metadata == {
        "source_file": "JUDa.xml.gz",
        "taxonomy": "jud",
        "title": "Recurso de apelação",
    }


def test_title_ignores_the_title_stmt_container(tmp_path):
    loader = make_loader(tmp_path, [{
        "id": "x",
        "meta": (
            "<ns0:titleStmt><ns0:title>JUD000012823j</ns0:title>"
            "<ns0:respStmt/></ns0:titleStmt>"
        ),
        "text": "texto",
    }])

    (document,) = list(loader.load())

    assert document.metadata["title"] == "JUD000012823j"


def test_load_skips_empty_and_non_string_text(tmp_path):
    loader = make_loader(tmp_path, [
        {"text": "   "},
        {"text": None},
        {"text": 123},
        {"text": "válido"},
    ])

    assert [d.content for d in list(loader.load())] == ["válido"]


def test_max_documents_and_override(tmp_path):
    records = [{"id": str(i), "text": f"doc {i}"} for i in range(10)]
    loader = make_loader(tmp_path, records, max_documents=2)

    assert len(list(loader.load())) == 2
    assert len(list(loader.load(5))) == 5
    assert len(list(loader.load(0))) == 10


def test_max_bytes_counts_utf8_bytes(tmp_path):
    records = [{"text": "ééééé"}, {"text": "ééééé"}]      # 10 bytes cada
    loader = make_loader(tmp_path, records, max_bytes=15)

    assert len(list(loader.load())) == 1


def test_inspect_reports_schema_and_sample(tmp_path):
    loader = make_loader(tmp_path, [{
        "id": "x",
        "source_file": "JUDa.xml.gz",
        "meta": "<teiHeader><title>T</title></teiHeader>",
        "text": "t" * 500,
    }])

    info = loader.inspect()

    assert info["dataset"] == "carolina-c4ai/corpus-carolina:jud"
    assert info["columns"] == ["id", "source_file", "meta", "text"]
    assert info["text_column_found"] is True
    assert info["text_length"] == 500
    assert len(info["sample"]["text"]) == 200


def test_invalid_json_points_to_the_line(tmp_path):
    path = tmp_path / "documents.jsonl"
    path.write_text("{não é json}\n", encoding="utf-8")
    loader = LocalCorpusLoaderService(path)

    with pytest.raises(ValueError, match="linha 1"):
        list(loader.load())
