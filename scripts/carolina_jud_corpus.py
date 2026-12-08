"""Extrai a taxonomia judicial do Corpus Carolina para uso local.

O repositório do Carolina é um dataset com script (``corpus-carolina.py``) e
arquivos TEI compactados. Este script lê diretamente os ``.xml.gz`` baixados
do Hugging Face, sem depender da biblioteca ``datasets``, de ``trust_remote_code``
ou de streaming. A saída é:

- ``documents.jsonl``: um documento por linha, com id, arquivo de origem,
  cabeçalho TEI (``meta``) e texto extraído dos parágrafos do ``body``;
- ``w2v_corpus.txt``: um parágrafo tokenizado por linha, no formato aceito por
  ``gensim.models.word2vec.LineSentence``;
- ``manifest.json``: contagens e bytes para comprovar o tamanho processado.

Uso:
    python scripts/carolina_jud_corpus.py
    python scripts/carolina_jud_corpus.py --limit-bytes 1000000000
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

TEI_NS = "{http://www.tei-c.org/ns/1.0}"
TOKEN = re.compile(r"\w+", re.UNICODE)


def _paragraphs(tei: ET.Element) -> list[str]:
    body = tei.find(f".//{TEI_NS}body")
    if body is None:
        return []
    return [
        paragraph.text
        for paragraph in body.findall(f"{TEI_NS}p")
        if paragraph.text and paragraph.text.strip()
    ]


def iter_documents(source: Path):
    """Gera (meta_xml, paragrafos) para cada documento TEI de um arquivo .gz."""
    with gzip.open(source, "rb") as handle:
        for _, tei in ET.iterparse(handle, events=("end",)):
            if tei.tag != f"{TEI_NS}TEI":
                continue
            header = tei.find(f"{TEI_NS}teiHeader")
            meta = ET.tostring(header, encoding="unicode") if header is not None else ""
            yield meta, _paragraphs(tei)
            tei.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/corpus-carolina/corpus/judicial_branch"),
        help="diretório com os arquivos JUD*.xml.gz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/carolina_jud"),
        help="diretório de saída",
    )
    parser.add_argument(
        "--limit-bytes",
        type=int,
        default=0,
        help="para depois de acumular N bytes de texto (0 = sem limite)",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=0,
        help="para depois de N documentos (0 = sem limite)",
    )
    args = parser.parse_args()

    sources = sorted(args.input.glob("*.xml.gz"))
    if not sources:
        raise SystemExit(f"nenhum .xml.gz encontrado em {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    documents_path = args.output / "documents.jsonl"
    corpus_path = args.output / "w2v_corpus.txt"

    started = time.time()
    documents = skipped_empty = paragraphs = tokens = text_bytes = lines = 0
    limit_reached = False

    with documents_path.open("w", encoding="utf-8") as docs_out, corpus_path.open(
        "w", encoding="utf-8"
    ) as corpus_out:
        for source in sources:
            file_docs = 0
            for meta, file_paragraphs in iter_documents(source):
                text = " ".join(file_paragraphs)
                if not text.strip():
                    skipped_empty += 1
                    continue

                content_bytes = len(text.encode("utf-8"))
                if args.limit_bytes > 0 and text_bytes + content_bytes > args.limit_bytes:
                    limit_reached = True
                    break
                if args.limit_docs > 0 and documents >= args.limit_docs:
                    limit_reached = True
                    break

                document_id = f"{source.stem}-{documents:07d}"
                docs_out.write(
                    json.dumps(
                        {
                            "id": document_id,
                            "source_file": source.name,
                            "meta": meta,
                            "text": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                for paragraph in file_paragraphs:
                    paragraph_tokens = TOKEN.findall(paragraph.lower())
                    if len(paragraph_tokens) >= 3:
                        corpus_out.write(" ".join(paragraph_tokens) + "\n")
                        lines += 1
                        tokens += len(paragraph_tokens)
                        paragraphs += 1

                documents += 1
                file_docs += 1
                text_bytes += content_bytes

            print(
                f"{source.name}: {file_docs} documentos | "
                f"{documents} no total | {text_bytes / 1024**2:.1f} MiB de texto",
                flush=True,
            )
            if limit_reached:
                break

    manifest = {
        "dataset": "carolina-c4ai/corpus-carolina",
        "taxonomy": "jud",
        "input_dir": str(args.input),
        "output_dir": str(args.output),
        "source_files": len(sources),
        "documents": documents,
        "documents_skipped_empty": skipped_empty,
        "paragraphs_for_w2v": paragraphs,
        "w2v_lines": lines,
        "w2v_tokens": tokens,
        "text_bytes": text_bytes,
        "text_gib": round(text_bytes / 1024**3, 4),
        "limit_bytes": args.limit_bytes,
        "limit_docs": args.limit_docs,
        "limit_reached": limit_reached,
        "elapsed_s": round(time.time() - started, 1),
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
