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
        seen_sources = set()
        for point in documents:
            payload = point.payload or {}
            text = payload.get("content") or payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            context_texts.append(text)
            document_id = payload.get("document_id")
            source = payload.get("source") or document_id
            url = payload.get("url")
            chunk_index = payload.get("chunk_index")
            section = payload.get("section") or None
            source_label = source or document_id or str(point.id)
            source_key = (source_label, section)
            if source_key not in seen_sources:
                score = getattr(point, "score", None)
                sources.append({
                    "document": source_label,
                    "section": section,
                    "retrieval_score": score,
                })
                seen_sources.add(source_key)

            citation_id = document_id or str(point.id)
            origin = url or source
            source_label = f"; source={origin}" if origin is not None else ""
            chunk_label = (
                f"; chunk_index={chunk_index}" if chunk_index is not None else ""
            )
            prompt_contexts.append(
                f"[document_id={citation_id}{source_label}{chunk_label}]\n{text}"
            )

        prompt = self.prompt_builder_service.build(question, prompt_contexts)
        answer = self.llm_service.generate(prompt)
        return ChatTrace(
            question=question,
            answer=answer,
            contexts=context_texts,
            sources=sources,
        )
