"""
src/vectorstore/build.py
------------------------
CLI script to build and save vector indices:
  - Supports naive and section_aware chunking
  - Supports minilm and bge_large embedders
  - Saves FAISS index + metadata to data/indexes/{chunker}_{embedder}/

CLI:
  python -m src.vectorstore.build --chunker section_aware --embedder minilm
  python -m src.vectorstore.build --chunker naive --embedder minilm
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from src.chunking.chunker import chunk_all_papers
from src.embedding.embedder import get_embedder
from src.utils.config import load_config, setup_logging
from src.vectorstore.store import create_vector_store

logger = logging.getLogger(__name__)


def build_index(
    chunker: str = "section_aware",
    embedder_key: str = "minilm",
    cfg: dict[str, Any] | None = None,
) -> Path:
    """
    Build vector store index for the given chunker and embedder.
    Returns path to the output index directory.
    """
    cfg = cfg or load_config()
    chunks_dir = Path(cfg["paths"]["chunks_dir"])
    indexes_dir = Path(cfg["paths"].get("indexes_dir", "data/indexes"))

    chunk_file = chunks_dir / f"{chunker}_chunks.jsonl"
    if not chunk_file.exists():
        logger.info("Chunk file %s not found. Running chunker...", chunk_file)
        chunks = chunk_all_papers(cfg, strategy=chunker)
    else:
        logger.info("Reading chunks from %s", chunk_file)
        chunks = []
        with chunk_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    chunks.append(json.loads(line))

    if not chunks:
        raise ValueError(f"No chunks available to index for chunker='{chunker}'")

    logger.info("Found %d chunks to embed and index", len(chunks))

    # Initialize embedder
    t0 = time.time()
    embedder = get_embedder(model_key=embedder_key, cfg=cfg)
    texts = [c["text"] for c in chunks]

    logger.info("Embedding %d chunks with '%s'...", len(texts), embedder_key)
    embeddings = embedder.embed_documents(texts, show_progress_bar=True)
    embed_time = time.time() - t0
    logger.info(
        "Computed %s embeddings in %.2fs (%.1f chunks/s)",
        embeddings.shape,
        embed_time,
        len(texts) / max(embed_time, 0.001),
    )

    # Initialize vector store
    backend = cfg.get("vectorstore", {}).get("backend", "faiss")
    store = create_vector_store(backend=backend, dimension=embedder.dimension)
    store.add(chunks, embeddings)

    # Output directory
    out_dir = indexes_dir / f"{chunker}_{embedder_key}"
    store.save(out_dir)

    # Write build summary
    build_summary = {
        "chunker": chunker,
        "embedder": embedder_key,
        "backend": backend,
        "total_chunks": len(chunks),
        "embedding_dimension": embedder.dimension,
        "embed_time_seconds": round(embed_time, 2),
        "index_dir": str(out_dir),
    }
    with (out_dir / "build_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(build_summary, fh, indent=2)

    logger.info("Vector index successfully built and saved to %s", out_dir)
    return out_dir


def main() -> None:
    setup_logging()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Build vector store index from paper chunks")
    parser.add_argument(
        "--chunker",
        choices=["section_aware", "naive"],
        default="section_aware",
        help="Chunking strategy (default: section_aware)",
    )
    parser.add_argument(
        "--embedder",
        choices=["minilm", "bge_large"],
        default="minilm",
        help="Embedding model key (default: minilm)",
    )
    args = parser.parse_args()

    build_index(chunker=args.chunker, embedder_key=args.embedder, cfg=cfg)


if __name__ == "__main__":
    main()
