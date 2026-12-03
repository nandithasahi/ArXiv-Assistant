"""
src/vectorstore/store.py
------------------------
Vector store abstractions for arXiv paper chunks:
  - FAISS index (IndexFlatIP for cosine similarity on L2-normalized vectors)
  - Numpy cosine index fallback (zero extra binary dependencies)
  - Metadata sidecar serialization
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss

    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False


class VectorStore:
    """Base interface for vector stores."""

    def add(self, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        raise NotImplementedError

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def save(self, index_dir: Path) -> None:
        raise NotImplementedError

    def load(self, index_dir: Path) -> None:
        raise NotImplementedError


class FAISSVectorStore(VectorStore):
    """
    FAISS-based vector store using IndexFlatIP (inner product).
    Preserves full chunk metadata in a companion metadata.json file.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.index = None
        self.metadata: list[dict[str, Any]] = []

    def _init_index(self) -> None:
        if not _FAISS_AVAILABLE:
            raise RuntimeError("FAISS is not installed. Please install faiss-cpu.")
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dimension)

    def add(self, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        """Add chunks and their float32 normalized embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
            )
        if len(chunks) == 0:
            return

        self.dimension = embeddings.shape[1]
        self._init_index()

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings)
        self.metadata.extend(chunks)
        logger.info(
            "Added %d vectors to FAISS index. Total: %d",
            len(chunks),
            self.index.ntotal,
        )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Search for top_k most similar chunks.
        Returns list of dicts: {'score': float, 'rank': int, 'chunk': dict}
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Search called on empty FAISS index.")
            return []

        k = min(top_k, self.index.ntotal)
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores, indices = self.index.search(q, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.metadata):
                continue
            chunk = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": float(score),
                "chunk": chunk,
            })
        return results

    def save(self, index_dir: Path) -> None:
        """Save FAISS index and metadata.json to directory."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)

        if self.index is not None and _FAISS_AVAILABLE:
            faiss_path = index_dir / "index.faiss"
            faiss.write_index(self.index, str(faiss_path))
            logger.info("Saved FAISS index to %s", faiss_path)

        meta_path = index_dir / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dimension": self.dimension,
                    "count": len(self.metadata),
                    "chunks": self.metadata,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        logger.info("Saved %d chunk metadata to %s", len(self.metadata), meta_path)

    def load(self, index_dir: Path) -> None:
        """Load FAISS index and metadata.json from directory."""
        index_dir = Path(index_dir)
        meta_path = index_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata not found in {index_dir}")

        with meta_path.open("r", encoding="utf-8") as fh:
            meta_data = json.load(fh)

        self.dimension = meta_data.get("dimension", 384)
        self.metadata = meta_data.get("chunks", [])

        faiss_path = index_dir / "index.faiss"
        if faiss_path.exists() and _FAISS_AVAILABLE:
            self.index = faiss.read_index(str(faiss_path))
            logger.info("Loaded FAISS index from %s (%d vectors)", faiss_path, self.index.ntotal)
        else:
            raise FileNotFoundError(f"FAISS index file not found at {faiss_path}")


class NumpyVectorStore(VectorStore):
    """
    Pure NumPy vector store using cosine similarity / dot product.
    Drop-in fallback when FAISS is unavailable or for lightweight testing.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.embeddings: np.ndarray | None = None
        self.metadata: list[dict[str, Any]] = []

    def add(self, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings")
        if len(chunks) == 0:
            return

        self.dimension = embeddings.shape[1]
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self.embeddings is None:
            self.embeddings = emb
        else:
            self.embeddings = np.vstack([self.embeddings, emb])

        self.metadata.extend(chunks)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if self.embeddings is None or len(self.metadata) == 0:
            return []

        q = query_vector.reshape(-1)
        # Dot product with all embeddings
        scores = np.dot(self.embeddings, q)
        k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "chunk": self.metadata[idx],
            })
        return results

    def save(self, index_dir: Path) -> None:
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        if self.embeddings is not None:
            np.save(index_dir / "embeddings.npy", self.embeddings)

        meta_path = index_dir / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "dimension": self.dimension,
                    "count": len(self.metadata),
                    "chunks": self.metadata,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )

    def load(self, index_dir: Path) -> None:
        index_dir = Path(index_dir)
        emb_path = index_dir / "embeddings.npy"
        meta_path = index_dir / "metadata.json"

        if not emb_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"Missing embeddings or metadata in {index_dir}")

        self.embeddings = np.load(emb_path)
        self.dimension = self.embeddings.shape[1]

        with meta_path.open("r", encoding="utf-8") as fh:
            meta_data = json.load(fh)
        self.metadata = meta_data.get("chunks", [])


def create_vector_store(backend: str = "faiss", dimension: int = 384) -> VectorStore:
    """Factory creating appropriate vector store."""
    if backend == "faiss" and _FAISS_AVAILABLE:
        return FAISSVectorStore(dimension=dimension)
    return NumpyVectorStore(dimension=dimension)
