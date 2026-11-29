from flask import Flask, jsonify, request
from qdrant_client import QdrantClient

#=============
# Imports
#=============

from .config.settings import settings
from .services.llm.chat_services import ChatService
from .services.llm.llm_services import LlmService
from .services.llm.prompt_builder import PromptBuilderService
from .services.rag.embedding_services import EmbeddingService
from .services.rag.ingestion_services import IngestionService
from .services.rag.job_service import JobRunner
from .services.rag.rag_services import RagService
from .services.rag.word2vec_services import Word2VecService
from .services.spliter.dataset_loader_service import DatasetLoaderService
from .services.spliter.markdown_services import MarkdownService
from .services.spliter.spliter_services import SpliterService
from .repositories.qdrant_repository import QdrantRepository


app = Flask(__name__)


#============
# Client
#============

qdrant_client = QdrantClient(
    url=settings.QDRANT_URL
)

qdrant_repository = QdrantRepository(qdrant_client)

#=============
# Services
#=============

embedding_service = EmbeddingService()
word2vec_service = Word2VecService()
embedders = {
    settings.VEC_SENTENCE: embedding_service,
    settings.VEC_W2V: word2vec_service,
}

dataset_loader_service = DatasetLoaderService(
    dataset_name=settings.HF_DATASET_NAME,
    split=settings.HF_DATASET_SPLIT,
    text_column=settings.HF_TEXT_COLUMN,
    max_documents=settings.HF_MAX_DOCUMENTS,
    max_bytes=settings.HF_MAX_BYTES,
)
markdown_service = MarkdownService()
spliter_service = SpliterService(embedders)
ingestion_service = IngestionService(
    dataset_loader_service,
    markdown_service,
    spliter_service,
    qdrant_repository,
    word2vec_service,
)
job_runner = JobRunner()

rag_service = RagService(
    embedding_service,
    ingestion_service,
    qdrant_repository,
)
prompt_builder_service = PromptBuilderService()
llm_service = LlmService()
chat_service = ChatService(
    rag_service,
    prompt_builder_service,
    llm_service,
)


def _int_arg(name: str):
    value = request.args.get(name)
    return int(value) if value not in (None, "") else None


#=============
# Rotas
#=============

@app.post("/health")
def health():
    try:
        return jsonify(
            {"message":"iniciado com sucesso!",
             "status":"ok"}),200

    except Exception as e:
        return jsonify({"error": str(e)}),500


# Mostra colunas e uma amostra do dataset configurado em HF_DATASET_NAME
@app.get("/dataset/inspect")
def dataset_inspect():
    try:
        return jsonify({"status": "ok", **dataset_loader_service.inspect()}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# treina o Word2Vec (segundo plano). ?max_docs=N  (0 = sem limite)
@app.post("/ingest/w2v")
def ingest_w2v():
    try:
        started = job_runner.start(
            "w2v", ingestion_service.train_word2vec, max_documents=_int_arg("max_docs"))
        return jsonify({"status": "started" if started else "busy"}), 202 if started else 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/ingest")
@app.post("/ingest/index")
def ingest():
    try:
        started = job_runner.start(
            "index", ingestion_service.ingest,
            max_documents=_int_arg("max_docs"),
            start_doc=_int_arg("start_doc") or 0,
        )
        return jsonify({"status": "started" if started else "busy"}), 202 if started else 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/ingest/status")
def ingest_status():
    return jsonify({**job_runner.snapshot(), "progress": ingestion_service.progress}), 200


@app.post("/chat")
def chat():
    try:
        data = request.get_json()
        question = data.get("message")

        if not question:
            return jsonify({"error":"mensagem é necessária"}),400

        response = chat_service.chat(question)

        return jsonify({
            "status": "ok",
            "message": response
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500