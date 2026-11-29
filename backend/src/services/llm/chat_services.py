from .llm_services import LlmService
from .prompt_builder import PromptBuilderService
from ..rag.rag_services import RagService
from ...repositories.qdrant_repository import QdrantRepository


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


    def chat(self, question):

        print("Iniciando a conversa")

        # Busca pelo banco vetorial dados proximos da pergunta

        documents = self.rag_service.retrieve(question)

        context_texts = []
        sources = []
        seen_sources = set()
        for point in documents:
            payload = point.payload or {}
            text = payload.get("content") or payload.get("text")
            if not text:
                continue

            context_texts.append(text)
            source = payload.get("source") or payload.get("document_id")
            section = payload.get("section") or None
            source_key = (source, section)
            if source and source_key not in seen_sources:
                sources.append({
                    "document": source,
                    "section": section,
                    "retrieval_score": point.score,
                })
                seen_sources.add(source_key)

        print(f"documentos gerados: {context_texts}")

        # Cria o prompt da mensagem 
        prompt = self.prompt_builder_service.build(question, context_texts)

        answer = self.llm_service.generate(prompt).strip()
        return {
            "answer": answer,
            "confidence": None,
            "sources": sources,
        }
        
