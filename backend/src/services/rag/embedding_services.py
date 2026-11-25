import requests

from ...config.settings import settings


class EmbeddingService:

    def __init__(self):
        pass

    def _post(self, texts: list[str]) -> list[list[float]]:
        # Chama o embedding do Ollama para uma lista de textos (uma requisição só)
        response = requests.post(
            f"{settings.OLLAMA_URL}/api/embed",
            json={
                "model": settings.OLLAMA_EMBEDDING_MODEL,
                "input": texts
            },
            timeout=120
        )
        response.raise_for_status()

        # Um vetor por texto, na mesma ordem da lista enviada
        return response.json()["embeddings"]

    def embed_documents(self, chunks: list[str], batch_size: int = 32) -> list[list[float]]:
        # Vetoriza chunks de documentos em lotes, com o prefixo de documento
        vectors = []
        for i in range(0, len(chunks), batch_size):
            batch = [
                settings.EMBED_DOC_PREFIX + chunk
                for chunk in chunks[i:i + batch_size]
            ]
            vectors.extend(self._post(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        # Vetoriza a pergunta do usuário, com o prefixo de consulta
        return self._post([settings.EMBED_QUERY_PREFIX + text])[0]

    def embed_chunk(self, chunk: str) -> list[float]:
        # Mantido por compatibilidade com o código existente
        return self.embed_documents([chunk])[0]

"""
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
"""