from ..spliter.markdown_services import MarkdownService
from ..spliter.spliter_services import SpliterService
from ...repositories.qdrant_repository import QdrantRepository
from ..spliter.dataset_loader_service import DatasetLoaderService
from qdrant_client.models import PointStruct

class IngestionService:


    def __init__(
        self,
        dataset_loader_service: DatasetLoaderService,
        markdown_service: MarkdownService,
        spliter_service: SpliterService,
        qdrant_repository: QdrantRepository
    ):
        self.dataset_loader_service = dataset_loader_service
        self.markdown_service = markdown_service
        self.spliter_service = spliter_service
        self.qdrant_repository = qdrant_repository
        self.BATCH_SIZE = 100       # Para gerar em lotes

    def ingest(self):
        # Pega do dataset escolhido os dados
        documents = self.dataset_loader_service.load()
        documents_processed = 0
        points_saved = 0

        # Chama MarkdownService para conversão
        for document in documents:
            documents_processed += 1

            markdown_document = self.markdown_service.convert(document) # vai retornar um str

            # Criacao do chunk
            chunks_with_embeddings = self.spliter_service.read_markdown(markdown_document,document.id,document.metadata)


            points = []

            for chunk, embedding in chunks_with_embeddings:
                point = PointStruct(
                    id = chunk.id,
                    vector=embedding,
                    payload={
                        "document_id": chunk.document_id,
                        "content": chunk.content,
                        "source": document.source,
                        **chunk.metadata
                    }
                )
                points.append(point)

                # Armazenamento em lote
                if len(points) >= self.BATCH_SIZE:
                    self.qdrant_repository.save(points)
                    points_saved += len(points)
                    points.clear()


            # Armazenamento no qdrant
            if points:
                self.qdrant_repository.save(points)
                points_saved += len(points)

        return {
            "documents_processed": documents_processed,
            "points_saved": points_saved,
        }




