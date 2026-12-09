import time

from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import PointStruct, ScoredPoint

from ..config.settings import settings


class QdrantRepository:

    def __init__(self, client):
        self.client = client
        self.collection_name = settings.QDRANT_COLLECTION

    # Realiza a criação de uma coleção com um ou mais vetores nomeados
    def create_collections(self, vector_sizes: dict[str, int]) -> bool:
        if self.client.collection_exists(self.collection_name):
            return False

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                name: models.VectorParams(
                    size=size,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=settings.HNSW_M,
                        ef_construct=settings.HNSW_EF_CONSTRUCT,
                    ),
                )
                for name, size in vector_sizes.items()
            },
        )

        print("Criacao da colection foi realizada com sucesso!\n")
        return True

    # Realiza a verificao da colecao
    def collection_exists(self) -> bool:
        return self.client.collection_exists(self.collection_name)

    # Verifica se o banco vetorial esta vazio
    def is_empty(self):

        if not self.collection_exists():
            return True

        count_result = self.client.count(collection_name=self.collection_name)
        return count_result.count == 0

    # Busca pelos pontos mais similares ao query_vector
    #   using    : nome do vetor nomeado a consultar ("sentence" ou "w2v_avg")
    #   exact    : True  = varredura completa (cosseno exato)
    #              False = busca aproximada pelo grafo HNSW
    #   hnsw_ef  : tamanho da lista de candidatos (só vale com exact=False)
    def search(
        self,
        query_vector,
        using: str,
        limit: int = 5,
        exact: bool = False,
        hnsw_ef: int | None = None,
        with_payload: bool = True,
    ) -> list[ScoredPoint]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=using,
            limit=limit,
            search_params=models.SearchParams(exact=exact, hnsw_ef=hnsw_ef),
            with_payload=with_payload,
        )
        return response.points

    # Realiza o salvamento dos pontos no banco (um lote por chamada).
    # Em ingestão massiva, wait=False evita que o cliente fique preso enquanto
    # o Qdrant indexa; o status final é conferido por wait_until_indexed().
    def save(self, points: list[PointStruct], wait: bool = False, retries: int = 3):
        retries = max(1, retries)
        last_exc = None
        for attempt in range(retries):
            try:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=wait,
                )
                return
            except (ResponseHandlingException, TimeoutError) as exc:
                last_exc = exc
                if attempt == retries - 1:
                    break
                time.sleep(2 ** attempt)
        raise last_exc

    # Espera o Qdrant terminar de indexar (status GREEN)
    def wait_until_indexed(self, timeout: int = 7200, poll: int = 2):
        start = time.time()
        while time.time() - start < timeout:
            info = self.client.get_collection(self.collection_name)
            if info.status == models.CollectionStatus.GREEN:
                return info
            time.sleep(poll)
        raise TimeoutError("A indexacao nao terminou dentro do tempo limite")

    # (Opcional, Passo 10) Altera o m do HNSW de um vetor, p.ex. m=0 durante o
    # upload em massa e m=16 depois, para construir o grafo uma unica vez
    def update_hnsw(self, vector_name: str, m: int):
        self.client.update_collection(
            collection_name=self.collection_name,
            vectors_config={
                vector_name: models.VectorParamsDiff(
                    hnsw_config=models.HnswConfigDiff(m=m)
                )
            },
        )

    # Retorna o client do qdrant
    def get_qdrant_client(self):
        return self.client