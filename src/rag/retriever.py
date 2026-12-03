"""
src/rag/retriever.py
--------------------
Retrieval components for RAG:
  - Dense retrieval (FAISS / VectorStore + Embedder)
  - BM25 lexical retrieval (rank-bm25)
  - Hybrid retrieval using Reciprocal Rank Fusion (RRF)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    from rank_bm25 import BM25Okapi

    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False

from src.embedding.embedder import Embedder, get_embedder
from src.utils.config import load_config
from src.vectorstore.store import FAISSVectorStore, NumpyVectorStore, VectorStore

logger = logging.getLogger(__name__)


def _tokenize_for_bm25(text: str) -> list[str]:
    """Simple lowercase alphanumeric word tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


class DenseRetriever:
    """Dense vector retriever using Embedder and VectorStore."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedder: Embedder,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.search(query_vec, top_k=top_k)


class BM25Retriever:
    """Lexical BM25 retriever over chunk texts."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        if not _BM25_AVAILABLE:
            raise RuntimeError("rank-bm25 is not installed.")
        self.chunks = chunks
        self.corpus = [_tokenize_for_bm25(c.get("text", "")) for c in chunks]
        self.bm25 = BM25Okapi(self.corpus)

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        tokens = _tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top_k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            results.append({
                "rank": rank,
                "score": float(scores[idx]),
                "chunk": self.chunks[idx],
            })
        return results


class HybridRetriever:
    """
    Hybrid retriever combining Dense and BM25 retrievers
    via Reciprocal Rank Fusion (RRF):
      RRF_score(d) = 1 / (k + rank_dense(d)) + 1 / (k + rank_bm25(d))
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ) -> None:
        self.dense = dense_retriever
        self.bm25 = bm25_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        dense_results = self.dense.retrieve(query, top_k=top_k * 2)
        bm25_results = self.bm25.retrieve(query, top_k=top_k * 2)

        scores: dict[str, float] = {}
        chunks_by_id: dict[str, dict[str, Any]] = {}

        # Dense ranks
        for res in dense_results:
            cid = res["chunk"].get("chunk_id", str(id(res["chunk"])))
            chunks_by_id[cid] = res["chunk"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + res["rank"])

        # BM25 ranks
        for res in bm25_results:
            cid = res["chunk"].get("chunk_id", str(id(res["chunk"])))
            chunks_by_id[cid] = res["chunk"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + res["rank"])

        # Sort by merged RRF score
        sorted_cids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]

        fused = []
        for rank, cid in enumerate(sorted_cids, start=1):
            fused.append({
                "rank": rank,
                "score": scores[cid],
                "chunk": chunks_by_id[cid],
            })
        return fused


class CrossEncoderReranker:
    """
    Cross-encoder reranker using sentence-transformers CrossEncoder
    (e.g. cross-encoder/ms-marco-MiniLM-L-6-v2) to rescore retrieved candidates.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._explicit_device = device
        self._model: Any = None

    def _get_device(self) -> str:
        if self._explicit_device and self._explicit_device != "auto":
            return self._explicit_device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            device = self._get_device()
            logger.info("Loading cross-encoder reranker '%s' on %s...", self.model_name, device)
            self._model = CrossEncoder(self.model_name, device=device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score (query, chunk_text) pairs and return top_k sorted results."""
        if not candidates:
            return []

        model = self._load_model()
        pairs = [(query, item.get("chunk", {}).get("text", "")) for item in candidates]
        scores = model.predict(pairs)

        rescored: list[dict[str, Any]] = []
        for item, score in zip(candidates, scores):
            updated = dict(item)
            updated["base_score"] = float(item.get("score", 0.0))
            updated["score"] = float(score)
            rescored.append(updated)

        rescored.sort(key=lambda x: x["score"], reverse=True)
        reranked = rescored[:top_k]
        for rank, item in enumerate(reranked, start=1):
            item["rank"] = rank
        return reranked


class RerankingRetriever:
    """Two-stage retriever: base retriever (dense or hybrid) -> CrossEncoderReranker."""

    def __init__(
        self,
        base_retriever: DenseRetriever | HybridRetriever,
        reranker: CrossEncoderReranker,
        candidate_k: int = 20,
    ) -> None:
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        fetch_k = max(top_k * 4, self.candidate_k)
        candidates = self.base_retriever.retrieve(query, top_k=fetch_k)
        return self.reranker.rerank(query, candidates, top_k=top_k)


def load_retriever(
    index_name: str = "section_aware_minilm",
    hybrid: bool = False,
    rerank: bool | None = None,
    cfg: dict[str, Any] | None = None,
) -> DenseRetriever | HybridRetriever | RerankingRetriever:
    """Load retriever from existing index directory."""
    cfg = cfg or load_config()
    indexes_dir = Path(cfg["paths"].get("indexes_dir", "data/indexes"))
    index_dir = indexes_dir / index_name

    if not index_dir.exists():
        raise FileNotFoundError(
            f"Index directory not found: {index_dir}. Run `python -m src.vectorstore.build` first."
        )

    # Determine embedder key
    embedder_key = "minilm" if "minilm" in index_name else "bge_large"
    embedder = get_embedder(embedder_key, cfg=cfg)

    faiss_file = index_dir / "index.faiss"
    if faiss_file.exists():
        store = FAISSVectorStore(dimension=embedder.dimension)
        store.load(index_dir)
    else:
        store = NumpyVectorStore(dimension=embedder.dimension)
        store.load(index_dir)

    dense = DenseRetriever(vector_store=store, embedder=embedder)

    base: DenseRetriever | HybridRetriever = dense
    if hybrid and _BM25_AVAILABLE:
        bm25 = BM25Retriever(chunks=store.metadata)
        base = HybridRetriever(dense_retriever=dense, bm25_retriever=bm25)

    rerank_cfg = cfg.get("reranker", {})
    use_rerank = rerank if rerank is not None else bool(rerank_cfg.get("enabled", False))
    if use_rerank:
        reranker = CrossEncoderReranker(
            model_name=rerank_cfg.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            device=rerank_cfg.get("device", "auto"),
        )
        return RerankingRetriever(
            base_retriever=base,
            reranker=reranker,
            candidate_k=int(rerank_cfg.get("candidate_k", 20)),
        )

    return base
