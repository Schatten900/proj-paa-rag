import json
import re
from pathlib import Path
from typing import Iterator

from ...model.Document import Document

_TITLE = re.compile(
    r"<(?:[\w.-]+:)?title\b[^>]*>(.*?)</(?:[\w.-]+:)?title\b>",
    re.IGNORECASE | re.DOTALL,
)


def _clean_title(meta: str) -> str | None:
    match = _TITLE.search(meta or "")
    if match is None:
        return None
    title = " ".join(match.group(1).split())
    return title or None


class LocalCorpusLoaderService:
    """Lê o corpus já extraído para JSONL, sem Hugging Face nem streaming.

    O arquivo é gerado por ``scripts/carolina_jud_corpus.py`` e tem uma linha
    JSON por documento, com os campos ``id``, ``source_file``, ``meta`` e
    ``text``. A leitura é linha a linha para não carregar o corpus inteiro na
    memória.
    """

    def __init__(
        self,
        path: str | Path,
        source: str = "carolina-c4ai/corpus-carolina:jud",
        taxonomy: str = "jud",
        max_documents: int | None = None,
        max_bytes: int = 0,
    ):
        self.path = Path(path)
        if self.path.is_dir():
            self.path = self.path / "documents.jsonl"
        self.source = source
        self.taxonomy = taxonomy
        self.max_documents = max_documents
        self.max_bytes = max_bytes

    def _records(self) -> Iterator[dict]:
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"JSON inválido em {self.path}, linha {line_number}: {exc}"
                    ) from exc

    def _metadata(self, record: dict) -> dict:
        metadata = {
            "source_file": record.get("source_file"),
            "taxonomy": self.taxonomy,
        }
        title = _clean_title(record.get("meta") or "")
        if title:
            metadata["title"] = title
        return metadata

    # Mostra o esquema e uma amostra do corpus local (rota GET /dataset/inspect)
    def inspect(self) -> dict:
        record = next(self._records())
        text = record.get("text")
        return {
            "dataset": self.source,
            "path": str(self.path),
            "taxonomy": self.taxonomy,
            "columns": list(record.keys()),
            "text_column": "text",
            "text_column_found": isinstance(text, str),
            "text_length": len(text) if isinstance(text, str) else None,
            "sample": {k: str(v)[:200] for k, v in record.items()},
        }

    # max_documents: None = usa o valor do construtor; 0 = sem limite
    def load(self, max_documents: int | None = None) -> Iterator[Document]:
        limit = self.max_documents if max_documents is None else (max_documents or None)

        total_bytes = 0
        documents_loaded = 0

        for position, record in enumerate(self._records()):
            if limit is not None and documents_loaded >= limit:
                break

            content = record.get("text")
            if not isinstance(content, str) or not content.strip():
                continue

            content_bytes = len(content.encode("utf-8"))
            if self.max_bytes > 0 and total_bytes + content_bytes > self.max_bytes:
                break

            total_bytes += content_bytes
            documents_loaded += 1
            yield Document(
                id=str(record.get("id") or position),
                content=content,
                source=self.source,
                metadata=self._metadata(record),
            )

        print(
            f"Total processado: {total_bytes / 1024**3:.3f} GiB "
            f"({documents_loaded} documentos) de {self.path}",
            flush=True,
        )
