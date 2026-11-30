from unittest.mock import Mock

from src.services.llm.chat_services import ChatService


def test_chat_trace_produces_a_ragas_record_with_reference():
    rag_service = Mock()
    rag_service.retrieve.return_value = []
    prompt_builder = Mock()
    prompt_builder.build.return_value = "prompt"
    llm_service = Mock()
    llm_service.generate.return_value = "resposta"
    service = ChatService(rag_service, prompt_builder, llm_service)

    trace = service.chat_with_trace("pergunta")

    assert trace.to_ragas_record(reference="resposta de referência") == {
        "user_input": "pergunta",
        "retrieved_contexts": [],
        "response": "resposta",
        "reference": "resposta de referência",
    }
