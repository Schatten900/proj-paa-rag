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

class _FakeEmbedder:
    def __init__(self, value):
        self.value = value

    def embed_documents(self, texts):
        return [self.value for _ in texts]


def test_read_markdown_returns_every_named_vector():
    service = SpliterService({"sentence": _FakeEmbedder([0.1]), "w2v_avg": _FakeEmbedder([0.2])})

    results = list(service.read_markdown("# T\n\nTexto simples.", "doc-1", {}))

    assert results
    assert set(results[0][1]) == {"sentence", "w2v_avg"}


def test_read_markdown_skips_chunks_without_w2v_vector():
    service = SpliterService({"sentence": _FakeEmbedder([0.1]), "w2v_avg": _FakeEmbedder(None)})

    assert list(service.read_markdown("# T\n\nTexto simples.", "doc-1", {})) == []