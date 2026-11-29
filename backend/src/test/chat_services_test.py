from unittest.mock import Mock

from src.services.llm.chat_services import ChatService
from src.services.llm.llm_services import LlmAnswer


def test_chat_trace_produces_a_ragas_record_with_reference():
    rag_service = Mock()
    rag_service.retrieve.return_value = []
    prompt_builder = Mock()
    prompt_builder.build.return_value = "prompt"
    llm_service = Mock()
    llm_service.generate.return_value = LlmAnswer("resposta", 25, [])
    service = ChatService(rag_service, prompt_builder, llm_service)

    trace = service.chat_with_trace("pergunta")

    assert trace.to_ragas_record(reference="resposta de referência") == {
        "user_input": "pergunta",
        "retrieved_contexts": [],
        "response": "resposta",
        "reference": "resposta de referência",
    }
    assert trace.confidence == 25
    assert trace.origin == []
    llm_service.generate.assert_called_once_with("prompt", allowed_citation_ids=set())


def test_chat_trace_validates_citations_against_retrieved_document_ids():
    rag_service = Mock()
    rag_service.retrieve.return_value = [
        Mock(
            id="point-1",
            payload={
                "document_id": "doc-1",
                "content": "Contexto recuperado",
                "source": "dataset",
            },
            score=0.9,
        )
    ]
    prompt_builder = Mock()
    prompt_builder.build.return_value = "prompt"
    llm_service = Mock()
    llm_service.generate.return_value = LlmAnswer(
        "Resposta [document_id=doc-1]", 90, ["doc-1"]
    )
    service = ChatService(rag_service, prompt_builder, llm_service)

    trace = service.chat_with_trace("pergunta")

    llm_service.generate.assert_called_once_with(
        "prompt", allowed_citation_ids={"doc-1"}
    )
    assert trace.sources[0]["document_id"] == "doc-1"
    assert trace.origin == ["doc-1"]
