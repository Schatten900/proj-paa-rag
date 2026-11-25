import os


class Settings:
    QDRANT_URL = os.getenv(
        "QDRANT_URL",
        "http://qdrant:6333"
    )

    QDRANT_COLLECTION = os.getenv(
        "QDRANT_COLLECTION",
        "knowledge_base"
    )

    OLLAMA_URL = os.getenv(
        "OLLAMA_URL",
        "http://ollama:11434"
    )

    OLLAMA_LLM_MODEL = os.getenv(
        "OLLAMA_LLM_MODEL",
        "qwen2.5:3b"  
    )

    OLLAMA_EMBEDDING_MODEL = os.getenv(
        "OLLAMA_EMBEDDING_MODEL",
        "nomic-embed-text"
    )

    VEC_W2V = "w2v_avg"
    VEC_SENTENCE = "sentence"

    W2V_DIM = int(os.getenv("W2V_DIM", "300"))
    SENT_DIM = int(os.getenv("SENT_DIM", "768"))        # nomic-embed-text = 768
    W2V_MODEL_PATH = os.getenv("W2V_MODEL_PATH", "/app/models/w2v.kv")

    EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "search_document: ")
    EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "search_query: ")

    HNSW_M = int(os.getenv("HNSW_M", "16"))
    HNSW_EF_CONSTRUCT = int(os.getenv("HNSW_EF_CONSTRUCT", "100"))


settings = Settings()