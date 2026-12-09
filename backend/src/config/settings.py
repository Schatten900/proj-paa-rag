import os


def _int_or_none(name: str, default: str):
    # 0 ou negativo = sem limite
    value = int(os.getenv(name, default))
    return value if value > 0 else None


class Settings:
    QDRANT_URL = os.getenv(
        "QDRANT_URL",
        "http://qdrant:6333"
    )

    QDRANT_COLLECTION = os.getenv(
        "QDRANT_COLLECTION",
        "knowledge_base"
    )

    QDRANT_TIMEOUT = float(os.getenv("QDRANT_TIMEOUT", "120"))

    OLLAMA_URL = os.getenv(
        "OLLAMA_URL",
        "http://ollama:11434"
    )

    OLLAMA_LLM_MODEL = os.getenv(
        "OLLAMA_LLM_MODEL",
        "qwen2.5:3b"  
    )

    RAGAS_EVALUATOR_MODEL = os.getenv(
        "RAGAS_EVALUATOR_MODEL",
        OLLAMA_LLM_MODEL
    )

    OLLAMA_EMBEDDING_MODEL = os.getenv(
        "OLLAMA_EMBEDDING_MODEL",
        "nomic-embed-text"
    )

    OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "500"))
    VEC_W2V = "w2v_avg"
    VEC_SENTENCE = "sentence"

    W2V_DIM = int(os.getenv("W2V_DIM", "300"))
    W2V_MIN_COUNT = int(os.getenv("W2V_MIN_COUNT", "5"))
    W2V_WORKERS = int(os.getenv("W2V_WORKERS", "2"))
    SENT_DIM = int(os.getenv("SENT_DIM", "768"))        # nomic-embed-text = 768
    W2V_MODEL_PATH = os.getenv("W2V_MODEL_PATH", "/app/models/w2v_local.kv")
    W2V_CORPUS_PATH = os.getenv("W2V_CORPUS_PATH", "/app/models/w2v_corpus.txt")

    EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "search_document: ")
    EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "search_query: ")
    EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "256"))

    HNSW_M = int(os.getenv("HNSW_M", "16"))
    HNSW_EF_CONSTRUCT = int(os.getenv("HNSW_EF_CONSTRUCT", "100"))

    # ===== dataset e ingestão =====
    HF_DATASET_NAME = os.getenv("HF_DATASET_NAME", "carolina-c4ai/corpus-carolina")
    HF_DATASET_SPLIT = os.getenv("HF_DATASET_SPLIT", "corpus")
    HF_DATASET_TAXONOMY = os.getenv("HF_DATASET_TAXONOMY", "jud")   # jud, leg, pub, soc, uni, wik, dat ou "all"
    HF_TEXT_COLUMN = os.getenv("HF_TEXT_COLUMN", "text")
    HF_MAX_DOCUMENTS = _int_or_none("HF_MAX_DOCUMENTS", "5")       # 0 = sem limite
    HF_MAX_BYTES = int(os.getenv("HF_MAX_BYTES", "0"))            # 0 = sem limite (usa o do loader)

    # Corpus local já extraído (ver scripts/carolina_jud_corpus.py). Quando
    # definido, ele tem precedência sobre o carregamento via Hugging Face.
    LOCAL_CORPUS_PATH = os.getenv("LOCAL_CORPUS_PATH", "")
    LOCAL_CORPUS_SOURCE = os.getenv(
        "LOCAL_CORPUS_SOURCE", f"{HF_DATASET_NAME}:{HF_DATASET_TAXONOMY}"
    )
    LOCAL_CORPUS_TAXONOMY = os.getenv("LOCAL_CORPUS_TAXONOMY", HF_DATASET_TAXONOMY)

    UPSERT_BATCH_SIZE = int(os.getenv("UPSERT_BATCH_SIZE", "64"))


settings = Settings()