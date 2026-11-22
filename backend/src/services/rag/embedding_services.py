import requests

from ...config.settings import settings

class EmbeddingService:

    def __init__(self):
        self.url = settings.OLLAMA_URL + "/api/embed"
        self.model = settings.OLLAMA_EMBEDDING_MODEL


    def embed_chunk(self, chunk: str) -> list[float]:
        return self.embed_chunks([chunk])[0]


    def embed_chunks(self, chunks: list[str]) -> list[list[float]]:
        # Chama o embedding do ollama para vetorizar o chunk recebido

        if not chunks:
            return []

        response = requests.post(
            self.url,
            json={
                "model": self.model,
                "input": chunks
            },
            timeout=120
        )
        if not response.ok:
            raise RuntimeError(
                f"Ollama /api/embed respondeu HTTP {response.status_code}: "
                f"{response.text}"
            )

        data = response.json()

        embeddings = data.get("embeddings")

        print(f"Embeddings gerados: {len(embeddings) if embeddings else 0}")

        if not embeddings or len(embeddings) != len(chunks):
            raise ValueError("Quantidade de embeddings retornada é inválida.")

        return embeddings