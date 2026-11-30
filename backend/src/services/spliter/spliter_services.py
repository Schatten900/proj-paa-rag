import re
import uuid
from typing import Iterator

#from ..rag.embedding_services import EmbeddingService
from ...model.Chunk import Chunk
from .markdown_parser_service import MarkdownParserService

class SpliterService:

    def __init__(self, embedders: dict | None, chunk_size: int = 1000, chunk_overlap: int = 100):
        if chunk_size <= 0:
            raise ValueError("chunk_size deve ser maior que zero.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap não pode ser negativo.")

        # {"sentence": EmbeddingService, "w2v_avg": Word2VecService}
        self.embedders = embedders or {}
        self.CHUNK_SIZE = chunk_size
        self.CHUNK_OVERLAP = chunk_overlap
        self.parser = MarkdownParserService()



    def parse(self, markdown: str) -> list[dict]:
        return self.parser.parse(markdown)

    @staticmethod
    def _section_prefix(sections: list[tuple[int, str]]) -> str:
        return "\n".join(f"{'#' * level} {title}" for level, title in sections)

    @classmethod
    def _render_content(cls, body: str, sections: list[tuple[int, str]]) -> str:
        prefix = cls._section_prefix(sections)
        return f"{prefix}\n\n{body}" if prefix else body

    @staticmethod
    def _split_table(content: str, max_size: int) -> list[str]:
        lines = content.splitlines()
        if len(lines) < 3:
            return [content]

        header = lines[:2]
        parts = []
        rows = []

        for row in lines[2:]:
            candidate = "\n".join([*header, *rows, row])
            if rows and len(candidate) > max_size:
                parts.append("\n".join([*header, *rows]))
                rows = [row]
            else:
                rows.append(row)

        if rows or not parts:
            parts.append("\n".join([*header, *rows]))

        return parts

    @staticmethod
    def _split_code(content: str, max_size: int) -> list[str]:
        lines = content.splitlines()
        if not lines:
            return [content]

        opening = re.match(r"^(\s*)(`{3,}|~{3,})(.*)$", lines[0])
        if opening is None:
            if len(content) <= max_size:
                return [content]

            parts = []
            body = []
            for line in lines:
                if body and len("\n".join([*body, line])) > max_size:
                    parts.append("\n".join(body))
                    body = [line]
                else:
                    body.append(line)
            if body:
                parts.append("\n".join(body))
            return parts

        indent, fence, _ = opening.groups()
        fence_char = fence[0]
        close_pattern = re.compile(rf"^\s*{re.escape(fence_char)}{{{len(fence)},}}\s*$")
        has_closing_fence = len(lines) > 1 and close_pattern.match(lines[-1]) is not None
        body_lines = lines[1:-1] if has_closing_fence else lines[1:]
        closing = lines[-1] if has_closing_fence else f"{indent}{fence}"

        parts = []
        body = []
        for line in body_lines:
            candidate = "\n".join([lines[0], *body, line, closing])
            if body and len(candidate) > max_size:
                parts.append("\n".join([lines[0], *body, closing]))
                body = [line]
            else:
                body.append(line)

        if body or not parts:
            parts.append("\n".join([lines[0], *body, closing]))

        return parts

    @staticmethod
    def _split_paragraph(content: str, max_size: int) -> list[str]:
        text = content.strip()
        if len(text) <= max_size:
            return [text]

        sentences = re.split(r"(?<=[.!?])\s+", text)
        pieces = []
        current = ""

        for sentence in sentences:
            if len(sentence) > max_size:
                if current:
                    pieces.append(current)
                    current = ""

                words = re.findall(r"\S+\s*", sentence)
                for word in words:
                    if len(word) > max_size:
                        if current:
                            pieces.append(current.rstrip())
                            current = ""
                        for offset in range(0, len(word), max_size):
                            pieces.append(word[offset:offset + max_size].rstrip())
                    elif len(current) + len(word) > max_size:
                        pieces.append(current.rstrip())
                        current = word
                    else:
                        current += word
                continue

            candidate = f"{current} {sentence}" if current else sentence
            if current and len(candidate) > max_size:
                pieces.append(current)
                current = sentence
            else:
                current = candidate

        if current:
            pieces.append(current.rstrip())

        return pieces

    def _overlap_tail(self, body: str, max_size: int) -> str:
        if self.CHUNK_OVERLAP == 0 or max_size <= 0:
            return ""

        target_size = min(self.CHUNK_OVERLAP, max_size)
        words = body.split()
        overlap_words = []
        for word in reversed(words):
            candidate = " ".join([word, *overlap_words])
            if len(candidate) > target_size:
                break
            overlap_words.insert(0, word)
        return " ".join(overlap_words)

    # Funcao para criar todos os chunks de um documento
    def create_chunks(self, markdown: str, document_id: str, metadata: dict) -> Iterator[Chunk]:

        elements = self.parse(markdown)
        chunk_idx = 0
        buffer = []
        sections = []

        def build_chunk(body: str) -> Chunk:
            nonlocal chunk_idx
            content = self._render_content(body, sections)

            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{document_id}:{chunk_idx}"
                )
            )

            chunk = Chunk(
                id=chunk_id,
                document_id=document_id,
                content=content,
                metadata={
                    **metadata,
                    "section": " > ".join(title for _, title in sections),
                    "chunk_index": chunk_idx
                }
            )

            chunk_idx += 1

            return chunk

        def body_size(parts: list[str]) -> int:
            body = "\n\n".join(parts)
            return len(self._render_content(body, sections))

        for elem in elements:
            element_type = elem["type"]

            if element_type == "heading":
                if buffer:
                    yield build_chunk("\n\n".join(buffer))
                    buffer = []

                level = elem["level"]
                title = elem["title"]
                sections = [(section_level, section_title)
                            for section_level, section_title in sections
                            if section_level < level]
                sections.append((level, title))
                continue

            raw_content = elem["content"]
            content = raw_content if element_type == "code" else raw_content.strip()
            if not content.strip():
                continue

            if element_type in {"table", "code"}:
                if buffer:
                    yield build_chunk("\n\n".join(buffer))
                    buffer = []

                prefix_size = len(self._section_prefix(sections)) + (2 if sections else 0)
                max_element_size = max(1, self.CHUNK_SIZE - prefix_size)
                parts = (self._split_table(content, max_element_size)
                         if element_type == "table"
                         else self._split_code(content, max_element_size))
                for part in parts:
                    yield build_chunk(part)
                continue

            if element_type in {"list", "blockquote"}:
                if buffer and body_size([*buffer, content]) > self.CHUNK_SIZE:
                    yield build_chunk("\n\n".join(buffer))
                    buffer = []
                if len(self._render_content(content, sections)) > self.CHUNK_SIZE:
                    yield build_chunk(content)
                    continue

            prefix_size = len(self._section_prefix(sections)) + (2 if sections else 0)
            max_text_size = max(1, self.CHUNK_SIZE - prefix_size)
            parts = self._split_paragraph(content, max_text_size)

            for part in parts:
                if body_size([*buffer, part]) <= self.CHUNK_SIZE:
                    buffer.append(part)
                    continue

                if buffer:
                    previous_body = "\n\n".join(buffer)
                    yield build_chunk(previous_body)
                    buffer = []

                    available_overlap = max_text_size - len(part) - 2
                    overlap = self._overlap_tail(previous_body, available_overlap)
                    if overlap:
                        buffer.append(overlap)

                if body_size([*buffer, part]) > self.CHUNK_SIZE:
                    if buffer:
                        yield build_chunk("\n\n".join(buffer))
                        buffer = []
                    yield build_chunk(part)
                else:
                    buffer.append(part)

        # Não deixa o último buffer sem ser processado.
        if buffer:
            yield build_chunk("\n\n".join(buffer))


    # Retorna cada chunk com os vetores nomeados que foram gerados.
    def read_markdown(self, markdown: str, document_id: str, metadata: dict
                      ) -> Iterator[tuple[Chunk, dict[str, list[float]]]]:

        chunks = list(self.create_chunks(markdown, document_id, metadata))

        if not chunks:
            return

        batch_size = 32
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [chunk.content for chunk in batch]

            per_model = {
                name: embedder.embed_documents(texts)
                for name, embedder in self.embedders.items()
            }

            for i, chunk in enumerate(batch):
                vectors: dict[str, list[float]] = {}
                for name, model_vectors in per_model.items():
                    vector = model_vectors[i]
                    if vector is not None:
                        vectors[name] = vector

                # Qdrant exige pelo menos um vetor nomeado por ponto.
                if not vectors:
                    continue

                yield chunk, vectors