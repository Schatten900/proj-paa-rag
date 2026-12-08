import os
import re
import time

from gensim.models.word2vec import LineSentence
from qdrant_client.models import PointStruct

from ...config.settings import settings
from ...model.Chunk import Chunk
from ...repositories.qdrant_repository import QdrantRepository
from ..spliter.dataset_loader_service import DatasetLoaderService
from ..spliter.markdown_services import MarkdownService
from ..spliter.spliter_services import SpliterService
from .word2vec_services import Word2VecService, tokenize

_LINES = re.compile(r"\n+")


class IngestionService:

    def __init__(
        self,
        dataset_loader_service: DatasetLoaderService,
        markdown_service: MarkdownService,
        spliter_service: SpliterService,
        qdrant_repository: QdrantRepository,
        word2vec_service: Word2VecService,
    ):
        self.dataset_loader_service = dataset_loader_service
        self.markdown_service = markdown_service
        self.spliter_service = spliter_service
        self.qdrant_repository = qdrant_repository
        self.word2vec_service = word2vec_service
        self.BATCH_SIZE = settings.UPSERT_BATCH_SIZE
        self.progress: dict = {}        # lido por GET /ingest/status

    # ---------- Word2Vec ----------

    # Passa pelo dataset UMA vez (download) e grava um arquivo local com um
    # parágrafo tokenizado por linha. O treino relê esse arquivo várias vezes.
    def build_w2v_corpus(self, max_documents: int | None = None) -> dict:
        path = settings.W2V_CORPUS_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)

        started = time.time()
        documents = lines = tokens_total = bytes_loaded = 0

        with open(path, "w", encoding="utf-8") as out:
            for document in self.dataset_loader_service.load(max_documents):
                documents += 1
                bytes_loaded += len(document.content.encode("utf-8"))
                for paragraph in _LINES.split(document.content):
                    tokens = tokenize(paragraph)
                    if len(tokens) >= 3:
                        out.write(" ".join(tokens) + "\n")
                        lines += 1
                        tokens_total += len(tokens)

                if documents % 50 == 0:
                    self.progress = {"phase": "w2v", "step": "corpus",
                                     "documents": documents, "tokens": tokens_total,
                                     "bytes_loaded": bytes_loaded,
                                     "elapsed_s": round(time.time() - started, 1)}

        return {"documents": documents, "bytes_loaded": bytes_loaded,
                "lines": lines, "tokens": tokens_total,
                "corpus_path": path, "elapsed_s": round(time.time() - started, 1)}

    def train_word2vec(self, max_documents: int | None = None) -> dict:
        started = time.time()
        stats = self.build_w2v_corpus(max_documents)

        self.progress = {"phase": "w2v", "step": "training", **stats}
        os.makedirs(os.path.dirname(settings.W2V_MODEL_PATH), exist_ok=True)

        # LineSentence é reiniciável (o gensim percorre o corpus várias vezes)
        try:
            self.word2vec_service.train(LineSentence(settings.W2V_CORPUS_PATH))
        except RuntimeError as exc:
            raise RuntimeError(
                f"O Word2Vec não treinou: o corpus tem {stats['tokens']} tokens em "
                f"{stats['documents']} documentos e nenhuma palavra atingiu o mínimo de "
                "5 ocorrências (min_count). Aumente max_docs (e HF_MAX_BYTES). "
                f"Detalhe do gensim: {exc}"
            ) from exc

        return {**stats,
                "vocab_size": len(self.word2vec_service.kv.key_to_index),
                "model_path": settings.W2V_MODEL_PATH,
                "total_elapsed_s": round(time.time() - started, 1)}

    # ---------- vetores + Qdrant ----------

    def _embed_chunks(self, pending: list[tuple[Chunk, str]]) -> list[PointStruct]:
        """Gera embeddings de um lote que pode atravessar vários documentos.

        Chamar o Ollama uma vez por documento (~19 chunks) desperdiça GPU.
        Acumular 256 chunks antes de chamar `embed_documents` foi validado a
        ~32 chunks/s na RX 6650 XT.
        """
        chunks = [chunk for chunk, _ in pending]
        texts = [chunk.content for chunk in chunks]
        per_model = {
            name: embedder.embed_documents(texts)
            for name, embedder in self.spliter_service.embedders.items()
        }

        points: list[PointStruct] = []
        for index, (chunk, source) in enumerate(pending):
            vectors = {}
            for name, model_vectors in per_model.items():
                vector = model_vectors[index]
                if vector is not None:
                    vectors[name] = vector

            # Qdrant exige pelo menos um vetor nomeado por ponto.
            if not vectors:
                continue

            points.append(PointStruct(
                id=chunk.id,                      # UUID5 determinístico: reingerir não duplica
                vector=vectors,                   # {"sentence": [...], "w2v_avg": [...]}
                payload={
                    **chunk.metadata,
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                    "source": source,
                },
            ))
        return points

    def ingest(self, max_documents: int | None = None, start_doc: int = 0) -> dict:
        if self.word2vec_service.kv is None and not os.path.exists(settings.W2V_MODEL_PATH):
            self.train_word2vec(max_documents=max_documents)

        self.qdrant_repository.create_collections({
            settings.VEC_SENTENCE: settings.SENT_DIM,
            settings.VEC_W2V: settings.W2V_DIM,
        })

        started = time.time()
        documents_processed = points_saved = bytes_indexed = 0
        points: list[PointStruct] = []
        pending: list[tuple[Chunk, str]] = []
        embed_batch_size = settings.EMBED_BATCH_SIZE

        def save_if_needed() -> None:
            nonlocal points_saved
            while len(points) >= self.BATCH_SIZE:
                batch = points[:self.BATCH_SIZE]
                del points[:self.BATCH_SIZE]
                self.qdrant_repository.save(batch)
                points_saved += len(batch)

        documents = self.dataset_loader_service.load(max_documents)

        for position, document in enumerate(documents):
            if position < start_doc:                 # retomada: só pula (sem embedding)
                continue

            bytes_indexed += len(document.content.encode("utf-8"))
            markdown_document = self.markdown_service.convert(document)

            for chunk in self.spliter_service.create_chunks(
                    markdown_document, document.id, document.metadata):
                pending.append((chunk, document.source))

            if len(pending) >= embed_batch_size:
                points.extend(self._embed_chunks(pending))
                pending.clear()
                save_if_needed()

            documents_processed += 1

            if documents_processed % 10 == 0:
                elapsed = time.time() - started
                self.progress = {
                    "phase": "index", "documents_processed": documents_processed,
                    "next_start_doc": start_doc + documents_processed,
                    "bytes_indexed": bytes_indexed,
                    "points_saved": points_saved + len(points),
                    "chunks_per_s": round((points_saved + len(points)) / max(elapsed, 1e-9), 2),
                    "elapsed_s": round(elapsed, 1),
                }

        if pending:
            points.extend(self._embed_chunks(pending))
            save_if_needed()

        if points:
            self.qdrant_repository.save(points)
            points_saved += len(points)

        self.progress = {"phase": "index", "step": "waiting_hnsw_index",
                         "points_saved": points_saved}
        info = self.qdrant_repository.wait_until_indexed()

        elapsed = time.time() - started
        return {
            "documents_processed": documents_processed,
            "bytes_indexed": bytes_indexed,
            "points_saved": points_saved,
            "chunks_per_s": round(points_saved / max(elapsed, 1e-9), 2),
            "elapsed_s": round(elapsed, 1),
            "collection_status": str(info.status),
        }