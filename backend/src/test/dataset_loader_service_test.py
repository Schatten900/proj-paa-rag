from src.services.spliter.dataset_loader_service import DatasetLoaderService

loader = DatasetLoaderService(
    dataset_name="sci-datasets/fineweb-edu-sci",
    split="train",
    text_column="text",
    max_bytes=10 * 1024 * 3
)

if __name__ == "__main__":
    for document in loader.load():

        print(f"ID: {document.id}")
        print(f"Source: {document.source}")
        print(f"Metadata: {document.metadata}")
        print(f"Content: {document.content[:200]}")
        print("-" * 50)