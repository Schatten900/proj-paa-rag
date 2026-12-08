import pytest

from src.services.spliter.spliter_services import SpliterService


def test_parser_returns_supported_markdown_blocks():
    service = SpliterService(None)
    markdown = """# Guia

Texto de introdução.

| Nome | Valor |
| --- | --- |
| item | 1 |

- primeiro
- segundo

```python
print('ok')
```
"""

    elements = service.parse(markdown)

    assert [element["type"] for element in elements] == [
        "heading",
        "paragraph",
        "table",
        "list",
        "code",
    ]
    assert elements[0]["title"] == "Guia"


def test_large_table_splits_between_rows_and_repeats_header():
    service = SpliterService(None, chunk_size=85, chunk_overlap=10)
    markdown = """# Dados

| Nome | Valor |
| --- | --- |
| alpha | 1234567890 |
| beta | 2345678901 |
| gamma | 3456789012 |
| delta | 4567890123 |
"""

    chunks = list(service.create_chunks(markdown, "doc-table", {}))
    table_chunks = [chunk for chunk in chunks if "| Nome | Valor |" in chunk.content]

    assert len(table_chunks) > 1
    assert all(chunk.metadata["section"] == "Dados" for chunk in table_chunks)
    assert all(chunk.content.count("| Nome | Valor |") == 1 for chunk in table_chunks)
    assert all("| --- | --- |" in chunk.content for chunk in table_chunks)
    rows = [line for chunk in table_chunks for line in chunk.content.splitlines()
            if line.startswith("|") and line not in {"| Nome | Valor |", "| --- | --- |"}]
    assert rows == [
        "| alpha | 1234567890 |",
        "| beta | 2345678901 |",
        "| gamma | 3456789012 |",
        "| delta | 4567890123 |",
    ]


def test_large_fenced_code_splits_only_between_lines():
    service = SpliterService(None, chunk_size=55, chunk_overlap=10)
    code_lines = [f"value_{index} = {index}" for index in range(1, 8)]
    markdown = "# Código\n\n```python\n" + "\n".join(code_lines) + "\n```\n"

    chunks = list(service.create_chunks(markdown, "doc-code", {}))

    assert len(chunks) > 1
    assert all(chunk.metadata["section"] == "Código" for chunk in chunks)
    assert all(chunk.content.count("```") == 2 for chunk in chunks)
    actual_lines = [line for chunk in chunks for line in chunk.content.splitlines()
                    if line.startswith("value_")]
    assert actual_lines == code_lines


def test_large_indented_code_preserves_indentation_and_line_boundaries():
    service = SpliterService(None, chunk_size=45)
    code_lines = [f"    value_{index} = {index}" for index in range(1, 7)]
    markdown = "# Código indentado\n\n" + "\n".join(code_lines)

    chunks = list(service.create_chunks(markdown, "doc-indented-code", {}))
    actual_lines = [line for chunk in chunks for line in chunk.content.splitlines()
                    if line.startswith("    value_")]

    assert len(chunks) > 1
    assert actual_lines == code_lines


def test_text_overlap_keeps_section_context_and_whole_words():
    service = SpliterService(None, chunk_size=90, chunk_overlap=12)
    markdown = (
        "# Guia\n\n"
        "Frase um tem detalhes suficientes. Frase dois também tem detalhes suficientes. "
        "Frase três conclui a ideia."
    )

    chunks = list(service.create_chunks(markdown, "doc-text", {}))

    assert len(chunks) == 2
    assert all(chunk.content.startswith("# Guia\n\n") for chunk in chunks)
    assert "suficientes." in chunks[0].content
    assert chunks[1].content.startswith("# Guia\n\nsuficientes.")
    assert all(len(chunk.content) <= service.CHUNK_SIZE for chunk in chunks)


def test_plain_text_without_headings_has_no_section_prefix():
    service = SpliterService(None, chunk_size=200)

    chunks = list(service.create_chunks("Texto simples de web.\nSegunda linha.", "doc", {}))

    assert len(chunks) == 1
    assert chunks[0].metadata["section"] == ""
    assert not chunks[0].content.startswith("#")


def test_chunk_ids_are_deterministic_for_the_same_document():
    service = SpliterService(None, chunk_size=60, chunk_overlap=0)
    markdown = "Frase um bem longa para forçar mais de um chunk. " * 6

    first = [chunk.id for chunk in service.create_chunks(markdown, "doc-1", {})]
    second = [chunk.id for chunk in service.create_chunks(markdown, "doc-1", {})]
    other = [chunk.id for chunk in service.create_chunks(markdown, "doc-2", {})]

    assert first == second
    assert len(set(first)) == len(first)
    assert first != other


# ---------- read_markdown: vetores nomeados ----------

class FakeEmbedder:
    def __init__(self, vector):
        self.vector = vector
        self.received = []

    def embed_documents(self, texts):
        self.received.append(list(texts))
        return [self.vector for _ in texts]


def test_read_markdown_returns_every_named_vector_for_each_chunk():
    sentence = FakeEmbedder([0.1, 0.2])
    w2v = FakeEmbedder([0.3])
    service = SpliterService({"sentence": sentence, "w2v_avg": w2v})

    results = list(service.read_markdown("# T\n\nTexto simples.", "doc-1", {"url": "u"}))

    assert len(results) == 1
    chunk, vectors = results[0]
    assert vectors == {"sentence": [0.1, 0.2], "w2v_avg": [0.3]}
    assert chunk.document_id == "doc-1"
    assert chunk.metadata["url"] == "u"
    # os embedders recebem exatamente o texto do chunk
    assert sentence.received == [[chunk.content]]


@pytest.mark.parametrize(
    ("sentence_vector", "w2v_vector", "expected_vectors"),
    [
        ([0.1], None, {"sentence": [0.1]}),
        (None, [0.3], {"w2v_avg": [0.3]}),
        (None, None, None),
    ],
)
def test_read_markdown_keeps_chunks_with_any_available_vector(
    sentence_vector, w2v_vector, expected_vectors
):
    service = SpliterService({
        "sentence": FakeEmbedder(sentence_vector),
        "w2v_avg": FakeEmbedder(w2v_vector),
    })

    results = list(service.read_markdown("# T\n\nTexto simples.", "doc-1", {}))

    if expected_vectors is None:
        assert results == []
    else:
        assert len(results) == 1
        assert results[0][1] == expected_vectors


def test_read_markdown_without_content_returns_nothing():
    service = SpliterService({"sentence": FakeEmbedder([0.1])})

    assert list(service.read_markdown("", "doc-1", {})) == []


def test_read_markdown_sends_chunks_in_batches_of_32():
    sentence = FakeEmbedder([0.1])
    service = SpliterService({"sentence": sentence}, chunk_size=30, chunk_overlap=0)
    markdown = "\n\n".join(f"Parágrafo número {i} com texto." for i in range(70))

    results = list(service.read_markdown(markdown, "doc-1", {}))

    assert len(results) > 32
    assert max(len(batch) for batch in sentence.received) <= 32
    assert sum(len(batch) for batch in sentence.received) == len(results)


def test_long_list_is_split_instead_of_emitted_as_one_oversized_chunk():
    service = SpliterService(None, chunk_size=90, chunk_overlap=0)
    markdown = "\n".join(f"- item {i} com algum texto" for i in range(20))

    chunks = list(service.create_chunks(markdown, "doc-1", {}))

    assert len(chunks) > 1
    assert all(len(chunk.content) <= 90 for chunk in chunks)