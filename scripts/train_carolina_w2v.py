"""Treina Word2Vec no corpus judicial local, com checkpoint por época.

O corpus de entrada é o ``w2v_corpus.txt`` gerado por
``scripts/carolina_jud_corpus.py``: um parágrafo tokenizado por linha. O
treino segue a configuração do backend (skip-gram, dimensão 300, janela 5,
min_count 5, 5 épocas), mas salva o ``KeyedVectors`` ao final de cada época
para não perder horas de processamento se o processo for interrompido.

Uso:
    python scripts/train_carolina_w2v.py
    python scripts/train_carolina_w2v.py --limit-lines 200000 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import islice
from pathlib import Path

from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence

ALPHA_START = 0.025
ALPHA_END = 0.0001


def epoch_alphas(epoch: int, total_epochs: int) -> tuple[float, float]:
    """Faixa de learning rate da época, equivalente ao schedule do gensim."""
    start = ALPHA_START + (ALPHA_END - ALPHA_START) * ((epoch - 1) / total_epochs)
    end = ALPHA_START + (ALPHA_END - ALPHA_START) * (epoch / total_epochs)
    return start, end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/carolina_jud/w2v_corpus.txt"),
        help="arquivo com um parágrafo tokenizado por linha",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/carolina_jud/w2v_jud.kv"),
        help="arquivo KeyedVectors de saída",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--vector-size", type=int, default=300)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--sg", type=int, default=1, choices=(0, 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-lines",
        type=int,
        default=0,
        help="usa só as N primeiras linhas (0 = corpus completo)",
    )
    args = parser.parse_args()

    if not args.corpus.is_file():
        raise SystemExit(f"corpus não encontrado: {args.corpus}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def sentences():
        lines = LineSentence(str(args.corpus))
        return islice(lines, args.limit_lines) if args.limit_lines > 0 else lines

    started = time.time()
    epoch_times: list[float] = []

    first_start, first_end = epoch_alphas(1, args.epochs)
    print(f"[w2v] época 1/{args.epochs} (alpha {first_start:.5f} -> {first_end:.5f})", flush=True)
    epoch_started = time.time()
    model = Word2Vec(
        sentences=sentences(),
        vector_size=args.vector_size,
        window=args.window,
        min_count=args.min_count,
        sg=args.sg,
        workers=args.workers,
        seed=args.seed,
        epochs=1,
        alpha=first_start,
        min_alpha=first_end,
    )
    epoch_times.append(round(time.time() - epoch_started, 1))
    model.wv.save(str(args.output))
    print(
        f"[w2v] época 1 concluída em {epoch_times[-1]}s | "
        f"vocab={len(model.wv.key_to_index)} | "
        f"linhas={model.corpus_count} | tokens={model.corpus_total_words}",
        flush=True,
    )

    for epoch in range(2, args.epochs + 1):
        start_alpha, end_alpha = epoch_alphas(epoch, args.epochs)
        print(
            f"[w2v] época {epoch}/{args.epochs} "
            f"(alpha {start_alpha:.5f} -> {end_alpha:.5f})",
            flush=True,
        )
        epoch_started = time.time()
        model.train(
            sentences(),
            total_examples=model.corpus_count,
            epochs=1,
            start_alpha=start_alpha,
            end_alpha=end_alpha,
        )
        epoch_times.append(round(time.time() - epoch_started, 1))
        model.wv.save(str(args.output))
        print(
            f"[w2v] época {epoch} concluída em {epoch_times[-1]}s | "
            f"vocab={len(model.wv.key_to_index)}",
            flush=True,
        )

    total_elapsed = round(time.time() - started, 1)
    vectors_path = Path(str(args.output) + ".vectors.npy")
    output_bytes = args.output.stat().st_size if args.output.exists() else None
    vectors_bytes = vectors_path.stat().st_size if vectors_path.exists() else None
    manifest = {
        "corpus": str(args.corpus),
        "corpus_bytes": args.corpus.stat().st_size,
        "output": str(args.output),
        "output_bytes": output_bytes,
        "vectors_npy": str(vectors_path),
        "vectors_npy_bytes": vectors_bytes,
        "model_total_bytes": (
            (output_bytes or 0) + (vectors_bytes or 0)
            if output_bytes is not None or vectors_bytes is not None
            else None
        ),
        "epochs": args.epochs,
        "workers": args.workers,
        "vector_size": args.vector_size,
        "window": args.window,
        "min_count": args.min_count,
        "sg": args.sg,
        "seed": args.seed,
        "limit_lines": args.limit_lines,
        "vocab_size": len(model.wv.key_to_index),
        "corpus_count": model.corpus_count,
        "corpus_total_words": model.corpus_total_words,
        "epoch_times_s": epoch_times,
        "total_elapsed_s": total_elapsed,
    }
    manifest_path = args.output.parent / "w2v_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
