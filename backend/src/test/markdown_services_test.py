from src.model.Document import Document
from src.services.spliter.markdown_services import MarkdownService
from src.services.spliter.spliter_services import SpliterService


def make_document(content="Texto do artigo.", **metadata):
    return Document(id="urn:uuid:123", content=content, source="org/dataset", metadata=metadata)


def test_convert_returns_only_the_text_when_there_is_no_title():
    markdown = MarkdownService().convert(make_document("  Texto do artigo.  \n"))

    assert markdown == "Texto do artigo."


def test_convert_uses_title_metadata_as_heading():
    markdown = MarkdownService().convert(make_document("Corpo.", title="Fotossíntese"))

    assert markdown == "# Fotossíntese\n\nCorpo."


def test_convert_does_not_leak_id_or_source_into_the_text():
    markdown = MarkdownService().convert(make_document())

    assert "urn:uuid" not in markdown
    assert "org/dataset" not in markdown
    assert "Documento" not in markdown


def test_chunks_of_converted_documents_do_not_repeat_boilerplate():
    document = make_document("Primeiro parágrafo.\n\nSegundo parágrafo.")
    markdown = MarkdownService().convert(document)

    chunks = list(SpliterService(None).create_chunks(markdown, document.id, {}))

    assert chunks
    assert all("urn:uuid" not in chunk.content for chunk in chunks)
    assert all(not chunk.content.startswith("#") for chunk in chunks)