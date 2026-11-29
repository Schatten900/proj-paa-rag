from typing import Iterator

from datasets import load_dataset

from ...model.Document import Document


def _clean(value):
    # Mantém só tipos simples: o payload do Qdrant precisa ser JSON
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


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

    def _open(self):
        return load_dataset(self.dataset_name, split=self.split, streaming=True)

    # Mostra o esquema real do dataset (rota GET /dataset/inspect)
    def inspect(self) -> dict:
        row = next(iter(self._open()))
        text = row.get(self.text_column)
        return {
            "dataset": self.dataset_name,
            "split": self.split,
            "columns": list(row.keys()),
            "text_column": self.text_column,
            "text_column_found": isinstance(text, str),
            "text_length": len(text) if isinstance(text, str) else None,
            "sample": {k: str(v)[:200] for k, v in row.items()},
        }

    # Gerador: cada chamada abre um novo stream (o treino do Word2Vec relê o corpus)
    # max_documents: None = usa o valor do construtor; 0 = sem limite
    def load(self, max_documents: int | None = None) -> Iterator[Document]:
        limit = self.max_documents if max_documents is None else (max_documents or None)

        total_bytes = 0
        documents_loaded = 0

        for idx, row in enumerate(self._open()):
            if limit is not None and documents_loaded >= limit:
                break

            content = row.get(self.text_column)

            if not isinstance(content, str) or not content.strip():
                continue

            content_bytes = len(content.encode("utf-8"))

            # Não ultrapassa o limite de bytes definido
            if total_bytes + content_bytes > self.max_bytes:
                break

            total_bytes += content_bytes

            metadata = {
                key: _clean(value)
                for key, value in row.items()
                if key != self.text_column
            }
            source_document_id = row.get("id")
            source_document_id = (
                str(source_document_id)
                if source_document_id is not None and str(source_document_id).strip()
                else None
            )
            metadata["source_document_id"] = source_document_id
            metadata["dataset_row_index"] = idx

            documents_loaded += 1
            yield Document(
                id=f"row:{idx}",
                content=content,
                source=self.dataset_name,
                metadata=metadata
            )

        print(f"Total processado: {total_bytes / 1024**3:.3f} GiB "
              f"({documents_loaded} documentos)", flush=True)