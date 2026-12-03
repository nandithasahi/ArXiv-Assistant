"""
src/embedding/embedder.py
-------------------------
Embedding generation with sentence-transformers:
  - Supports all-MiniLM-L6-v2 and BAAI/bge-large-en-v1.5
  - Automatic query prefix for asymmetric search (e.g. BGE)
  - L2-normalization for cosine similarity with inner product
  - Disk-backed caching (hash-keyed) to prevent redundant forward passes
  - Automatic device detection (cuda / mps / cpu)

Outputs:
  Cached embedding vectors in data/embedding_cache/

CLI:
  python -m src.embedding.embedder --model minilm --chunks data/chunks/section_aware_chunks.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def _compute_cache_key(model_name: str, text: str) -> str:
    """Compute sha256 cache key from model identifier + text."""
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"::")
    h.update(text.encode("utf-8"))
    return h.hexdigest()


class Embedder:
    """
    Sentence-Transformers wrapper supporting batching, L2-normalization,
    asymmetric query prefixing, and disk caching.
    """

    def __init__(
        self,
        model_key: str = "minilm",
        cfg: dict[str, Any] | None = None,
        device: str | None = None,
        use_cache: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        emb_cfg = self.cfg.get("embedding", {})
        models_cfg = emb_cfg.get("models", {})

        if model_key in models_cfg:
            m_info = models_cfg[model_key]
            self.model_name: str = m_info.get("name", "sentence-transformers/all-MiniLM-L6-v2")
            self.query_prefix: str = m_info.get("query_prefix", "")
            self.batch_size: int = m_info.get("batch_size", 32)
            self.normalize: bool = m_info.get("normalize", True)
        else:
            self.model_name = model_key
            self.query_prefix = ""
            self.batch_size = 32
            self.normalize = True

        self.model_key = model_key
        self.use_cache = use_cache
        self.cache_dir = Path(emb_cfg.get("cache_dir", "data/embedding_cache")) / model_key
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._explicit_device = device
        self.device = device or "cpu"

        self._model = None
        self._dim: int | None = None

    def _get_device(self) -> str:
        if self._explicit_device is not None:
            return self._explicit_device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self) -> Any:
        if self._model is None:
            self.device = self._get_device()
            logger.info("Loading embedding model '%s' on %s...", self.model_name, self.device)
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            test_vec = self._model.encode(["test"], normalize_embeddings=self.normalize)
            self._dim = int(test_vec.shape[1])
            logger.info("Model loaded. Embedding dimension: %d", self._dim)
        return self._model

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._load_model()
        return self._dim or 384

    def embed_documents(
        self,
        texts: Sequence[str],
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """
        Embed a list of document chunks.
        Checks cache for each chunk; only calls model on cache misses.
        Returns:
            np.ndarray of shape (len(texts), dimension), float32.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        n = len(texts)
        results: list[np.ndarray | None] = [None] * n
        miss_indices: list[int] = []
        miss_texts: list[str] = []

        if self.use_cache:
            for i, text in enumerate(texts):
                ckey = _compute_cache_key(self.model_name, text)
                cpath = self.cache_dir / f"{ckey}.npy"
                if cpath.exists():
                    try:
                        results[i] = np.load(cpath)
                    except Exception:
                        miss_indices.append(i)
                        miss_texts.append(text)
                else:
                    miss_indices.append(i)
                    miss_texts.append(text)
        else:
            miss_indices = list(range(n))
            miss_texts = list(texts)

        if miss_texts:
            logger.info(
                "Encoding %d documents (%d cache hits, %d misses)",
                n,
                n - len(miss_texts),
                len(miss_texts),
            )
            model = self._load_model()
            encoded: np.ndarray = model.encode(
                miss_texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=self.normalize,
            )
            encoded = encoded.astype(np.float32)

            for idx, vec in zip(miss_indices, encoded):
                results[idx] = vec
                if self.use_cache:
                    ckey = _compute_cache_key(self.model_name, texts[idx])
                    cpath = self.cache_dir / f"{ckey}.npy"
                    try:
                        np.save(cpath, vec)
                    except Exception as e:
                        logger.warning("Failed to save cache for %s: %s", ckey, e)

        return np.vstack(results).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single search query, prepending query_prefix (e.g. for BGE).
        Returns:
            1D np.ndarray of shape (dimension,), float32.
        """
        model = self._load_model()
        formatted_query = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec: np.ndarray = model.encode(
            [formatted_query],
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )[0]
        return vec.astype(np.float32)


def get_embedder(model_key: str = "minilm", cfg: dict[str, Any] | None = None) -> Embedder:
    """Convenience factory function."""
    return Embedder(model_key=model_key, cfg=cfg)


def main() -> None:
    setup_logging()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Generate embeddings for chunks")
    parser.add_argument(
        "--model",
        choices=["minilm", "bge_large"],
        default="minilm",
        help="Embedding model key (default: minilm)",
    )
    parser.add_argument(
        "--chunks",
        default="data/chunks/section_aware_chunks.jsonl",
        help="Path to chunks JSONL file",
    )
    args = parser.parse_args()

    chunks_file = Path(args.chunks)
    if not chunks_file.exists():
        logger.error("Chunks file not found: %s", chunks_file)
        return

    texts: list[str] = []
    with chunks_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                texts.append(item.get("text", ""))

    logger.info("Loaded %d chunks from %s", len(texts), chunks_file)
    embedder = get_embedder(args.model, cfg)
    vecs = embedder.embed_documents(texts, show_progress_bar=True)
    logger.info("Computed embeddings shape: %s", vecs.shape)


if __name__ == "__main__":
    main()
