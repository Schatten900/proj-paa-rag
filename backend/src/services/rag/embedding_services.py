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

    def _post_with_retry(self, texts: list[str]) -> list[list[float]]:
        """Chama o Ollama e, em caso de HTTP 400, divide o lote.

        O Ollama pode rejeitar um lote grande (por memória ou limite interno)
        mesmo quando cada texto individual é aceito. Dividir pela metade evita
        perder toda a indexação; no limite, um único texto é truncado.
        """
        try:
            return self._post(texts)
        except requests.HTTPError as exc:
            response = exc.response
            status = response.status_code if response is not None else None
            if status != 400:
                raise

            detail = response.text[:500] if response is not None else ""
            if len(texts) > 1:
                middle = len(texts) // 2
                print(
                    f"[embed] HTTP 400 com {len(texts)} textos; "
                    f"dividindo em {middle}+{len(texts) - middle}. Detalhe: {detail}",
                    flush=True,
                )
                return (
                    self._post_with_retry(texts[:middle])
                    + self._post_with_retry(texts[middle:])
                )

            truncated = texts[0][:4000]
            print(
                f"[embed] HTTP 400 em um texto de {len(texts[0])} chars; "
                f"truncando para {len(truncated)}. Detalhe: {detail}",
                flush=True,
            )
            return self._post([truncated])

    def embed_documents(self, chunks: list[str], batch_size: int | None = None) -> list[list[float]]:
        # Vetoriza chunks de documentos em lotes, com o prefixo de documento.
        # 256 foi validado no Ollama nativo (Vulkan/RX 6650 XT) a ~32 chunks/s.
        if batch_size is None:
            batch_size = settings.EMBED_BATCH_SIZE
        vectors = []
        for i in range(0, len(chunks), batch_size):
            batch = [
                settings.EMBED_DOC_PREFIX + chunk
                for chunk in chunks[i:i + batch_size]
            ]
            vectors.extend(self._post_with_retry(batch))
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