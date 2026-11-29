from dataclasses import dataclass
from typing import Any

from ...config.settings import settings
from .llm_services import LlmService
from .prompt_builder import PromptBuilderService
from ..rag.rag_services import RagService


@dataclass
class ChatTrace:
    question: str
    answer: str
    contexts: list[str]
    sources: list[dict[str, Any]]
    confidence: float
    origin: list[str]

    def to_ragas_record(self, reference: str | None = None) -> dict[str, Any]:
        record = {
            "user_input": self.question,
            "retrieved_contexts": self.contexts,
            "response": self.answer,
        }
        if reference is not None:
            record["reference"] = reference
        return record


class ChatService:
    def __init__(
        self,
        rag_service: RagService,
        prompt_builder_service: PromptBuilderService,
        llm_service: LlmService,
    ):
        self.rag_service = rag_service
        self.prompt_builder_service = prompt_builder_service
        self.llm_service = llm_service


    def chat(
        self,
        question: str,
        using: str = settings.VEC_SENTENCE,
        limit: int = 3,
        exact: bool = False,
        hnsw_ef: int | None = None,
    ) -> str:
        return self.chat_with_trace(
            question,
            using=using,
            limit=limit,
            exact=exact,
            hnsw_ef=hnsw_ef,
        ).answer

    def chat_with_trace(
        self,
        question: str,
        using: str = settings.VEC_SENTENCE,
        limit: int = 3,
        exact: bool = False,
        hnsw_ef: int | None = None,
    ) -> ChatTrace:
        print("Iniciando a conversa")

        documents = self.rag_service.retrieve(
            question,
            using=using,
            limit=limit,
            exact=exact,
            hnsw_ef=hnsw_ef,
        )

        context_texts = []
        prompt_contexts = []
        sources = []
        for point in documents:
            payload = point.payload or {}
            text = payload.get("content") or payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            document_id = payload.get("document_id")
            citation_id = str(document_id if document_id is not None else point.id)
            source = payload.get("source")
            url = payload.get("url")
            chunk_index = payload.get("chunk_index")

            origin = url or source
            source_label = f"; source={origin}" if origin is not None else ""
            chunk_label = (
                f"; chunk_index={chunk_index}" if chunk_index is not None else ""
            )
            prompt_contexts.append(
                f"[document_id={citation_id}{source_label}{chunk_label}]\n{text}"
            )
            context_texts.append(text)

            citation = {
                "citation_id": citation_id,
                "document_id": document_id,
                "point_id": str(point.id),
                "source": source,
                "url": url,
                "chunk_index": chunk_index,
                "section": payload.get("section"),
            }
            if payload.get("source_document_id") is not None:
                citation["source_document_id"] = payload["source_document_id"]
            if payload.get("dataset_row_index") is not None:
                citation["dataset_row_index"] = payload["dataset_row_index"]
            score = getattr(point, "score", None)
            if score is not None:
                citation["score"] = score
            sources.append(citation)

        prompt = self.prompt_builder_service.build(question, prompt_contexts)
        llm_answer = self.llm_service.generate(
            prompt,
            allowed_citation_ids={source["citation_id"] for source in sources},
        )
        return ChatTrace(
            question=question,
            answer=llm_answer.message,
            contexts=context_texts,
            sources=sources,
            confidence=llm_answer.confidence,
            origin=llm_answer.origin,
        )
