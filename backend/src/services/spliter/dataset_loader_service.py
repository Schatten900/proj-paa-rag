
from typing import Iterator

from datasets import load_dataset

from src.model.Document import Document


class DatasetLoaderService:

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        text_column: str = "text",
        max_documents: int | None = None,
        max_bytes: int = 10 * 1024**3
    ):
        self.dataset_name = dataset_name
        self.split = split
        self.text_column = text_column
        self.max_documents = max_documents
        self.max_bytes = max_bytes

    def load(self) -> Iterator[Document]:

        dataset = load_dataset(
            self.dataset_name,
            split=self.split,
            streaming=True
        )

        total_bytes = 0
        documents_loaded = 0

        for idx, row in enumerate(dataset):
            if (self.max_documents is not None
                    and documents_loaded >= self.max_documents):
                break

            content = row.get(self.text_column)

            if not isinstance(content, str) or not content.strip():
                continue

            content_bytes = len(content.encode("utf-8"))

            # Nao ultrapassa o limite definido (10GB)
            if total_bytes + content_bytes > self.max_bytes:
                break

            total_bytes += content_bytes

            metadata = {
                key: value
                for key, value in row.items()
                if key != self.text_column
            }

            documents_loaded += 1
            yield Document(
                id=str(row.get("id") or idx),
                content=content,
                source=self.dataset_name,
                metadata=metadata
            )

        print(f"Total processado: {total_bytes / 1024**3:.2f} GiB")
