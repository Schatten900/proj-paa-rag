import os


class Settings:
    HF_DATASET_NAME = os.getenv(
        "HF_DATASET_NAME",
        "sci-datasets/fineweb-edu-sci"
    )
    HF_MAX_DOCUMENTS = int(os.getenv("HF_MAX_DOCUMENTS", "5"))          # max documentos = 100000000
    HF_MAX_BYTES = int(os.getenv("HF_MAX_BYTES", str(5 * 1024 * 1024))) # 10737418240 bytes para os 10gb 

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

    OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "500"))


settings = Settings()