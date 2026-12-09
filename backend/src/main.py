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
from .services.rag.rag_services import QueryEmbeddingError, RagService
from .services.rag.word2vec_services import Word2VecService
from .services.spliter.dataset_loader_service import DatasetLoaderService
from .services.spliter.local_corpus_loader_service import LocalCorpusLoaderService
from .services.spliter.markdown_services import MarkdownService
from .services.spliter.spliter_services import SpliterService
from .repositories.qdrant_repository import QdrantRepository


app = Flask(__name__)


#============
# Client
#============

qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    timeout=settings.QDRANT_TIMEOUT,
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

if settings.LOCAL_CORPUS_PATH:
    dataset_loader_service = LocalCorpusLoaderService(
        path=settings.LOCAL_CORPUS_PATH,
        source=settings.LOCAL_CORPUS_SOURCE,
        taxonomy=settings.LOCAL_CORPUS_TAXONOMY,
        max_documents=settings.HF_MAX_DOCUMENTS,
        max_bytes=settings.HF_MAX_BYTES,
    )
else:
    dataset_loader_service = DatasetLoaderService(
        dataset_name=settings.HF_DATASET_NAME,
        split=settings.HF_DATASET_SPLIT,
        text_column=settings.HF_TEXT_COLUMN,
        max_documents=settings.HF_MAX_DOCUMENTS,
        max_bytes=settings.HF_MAX_BYTES,
        taxonomy=settings.HF_DATASET_TAXONOMY,
    )
markdown_service = MarkdownService()
spliter_service = SpliterService(embedders, batch_size=settings.EMBED_BATCH_SIZE)
ingestion_service = IngestionService(
    dataset_loader_service,
    markdown_service,
    spliter_service,
    qdrant_repository,
    word2vec_service,
)
job_runner = JobRunner()

rag_service = RagService(
    embedders,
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
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "o corpo deve ser um objeto JSON"}), 400

        question = data.get("message")

        if not isinstance(question, str) or not question.strip():
            return jsonify({"error":"mensagem é necessária"}),400

        using = data.get("using", settings.VEC_SENTENCE)
        if not isinstance(using, str) or using not in embedders:
            return jsonify({
                "error": f"'using' deve ser um de: {', '.join(embedders)}"
            }), 400

        exact = data.get("exact", False)
        if type(exact) is not bool:
            return jsonify({"error": "'exact' deve ser booleano"}), 400

        limit = data.get("limit", 3)
        if type(limit) is not int or limit < 1:
            return jsonify({"error": "'limit' deve ser um inteiro positivo"}), 400

        hnsw_ef = data.get("hnsw_ef")
        if hnsw_ef is not None and (type(hnsw_ef) is not int or hnsw_ef < 1):
            return jsonify({"error": "'hnsw_ef' deve ser um inteiro positivo"}), 400
        if exact and hnsw_ef is not None:
            return jsonify({
                "error": "'hnsw_ef' só pode ser usado com 'exact': false"
            }), 400

        result = chat_service.chat_with_trace(
            question,
            using=using,
            limit=limit,
            exact=exact,
            hnsw_ef=hnsw_ef,
        )

        return jsonify({
            "status": "ok",
            "answer": result.answer,
            "confidence": None,
            "sources": result.sources,
        }), 200

    except QueryEmbeddingError as e:
        return jsonify({"error": str(e)}), 422
    except Exception as e:
        return jsonify({"error": str(e)}), 500