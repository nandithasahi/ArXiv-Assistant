"""
tests/test_rag.py
-----------------
Unit tests for Stage 3: retrievers, generator backends, prompt formatting, and RAG pipeline.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.rag.generator import FallbackGenerator
from src.rag.pipeline import RAGPipeline, format_context_prompt
from src.rag.retriever import BM25Retriever, DenseRetriever, HybridRetriever, RerankingRetriever


@pytest.fixture
def sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "c1",
            "arxiv_id": "2106.09685",
            "title": "LoRA: Low-Rank Adaptation of Large Language Models",
            "section": "method",
            "text": "LoRA freezes the pre-trained model weights and injects trainable rank decomposition matrices into Transformer layers.",
        },
        {
            "chunk_id": "c2",
            "arxiv_id": "2305.14314",
            "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
            "section": "method",
            "text": "QLoRA introduces 4-bit NormalFloat (NF4) quantization and double quantization to reduce memory footprint without degrading performance.",
        },
    ]


class TestRetrievers:
    def test_dense_retriever(self, sample_chunks: list[dict]) -> None:
        mock_store = MagicMock()
        mock_store.search.return_value = [
            {"rank": 1, "score": 0.95, "chunk": sample_chunks[0]}
        ]
        mock_embedder = MagicMock()
        mock_embedder.embed_query.return_value = np.array([0.1, 0.2], dtype=np.float32)

        retriever = DenseRetriever(vector_store=mock_store, embedder=mock_embedder)
        results = retriever.retrieve("How does LoRA work?", top_k=1)

        assert len(results) == 1
        assert results[0]["chunk"]["arxiv_id"] == "2106.09685"
        mock_embedder.embed_query.assert_called_once_with("How does LoRA work?")

    def test_bm25_retriever(self, sample_chunks: list[dict]) -> None:
        bm25 = BM25Retriever(chunks=sample_chunks)
        results = bm25.retrieve("NormalFloat quantization", top_k=1)

        assert len(results) == 1
        assert results[0]["chunk"]["arxiv_id"] == "2305.14314"

    def test_hybrid_retriever_rrf(self, sample_chunks: list[dict]) -> None:
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [
            {"rank": 1, "score": 0.9, "chunk": sample_chunks[0]},
            {"rank": 2, "score": 0.8, "chunk": sample_chunks[1]},
        ]
        mock_bm25 = MagicMock()
        mock_bm25.retrieve.return_value = [
            {"rank": 1, "score": 1.5, "chunk": sample_chunks[1]},
            {"rank": 2, "score": 0.5, "chunk": sample_chunks[0]},
        ]

        hybrid = HybridRetriever(dense_retriever=mock_dense, bm25_retriever=mock_bm25, rrf_k=60)
        results = hybrid.retrieve("LoRA vs QLoRA", top_k=2)

        assert len(results) == 2
        # Both chunks present in top results
        found_ids = {r["chunk"]["arxiv_id"] for r in results}
        assert "2106.09685" in found_ids
        assert "2305.14314" in found_ids

    def test_reranking_retriever(self, sample_chunks: list[dict]) -> None:
        mock_base = MagicMock()
        mock_base.retrieve.return_value = [
            {"rank": 1, "score": 0.4, "chunk": sample_chunks[0]},
            {"rank": 2, "score": 0.3, "chunk": sample_chunks[1]},
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            {"rank": 1, "score": 8.2, "base_score": 0.3, "chunk": sample_chunks[1]},
        ]

        reranked = RerankingRetriever(base_retriever=mock_base, reranker=mock_reranker, candidate_k=10)
        results = reranked.retrieve("What is NF4 in QLoRA?", top_k=1)

        assert len(results) == 1
        assert results[0]["chunk"]["arxiv_id"] == "2305.14314"
        mock_base.retrieve.assert_called_once_with("What is NF4 in QLoRA?", top_k=10)
        mock_reranker.rerank.assert_called_once()


class TestRAGPipeline:
    def test_format_context_prompt(self, sample_chunks: list[dict]) -> None:
        retrieved = [{"rank": 1, "score": 0.9, "chunk": sample_chunks[0]}]
        prompt = format_context_prompt("What is LoRA?", retrieved)

        assert "2106.09685" in prompt
        assert "What is LoRA?" in prompt
        assert "Instructions:" in prompt

    def test_end_to_end_pipeline(self, sample_chunks: list[dict]) -> None:
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"rank": 1, "score": 0.92, "chunk": sample_chunks[0]},
            {"rank": 2, "score": 0.85, "chunk": sample_chunks[1]},
        ]
        fallback_gen = FallbackGenerator()

        pipeline = RAGPipeline(
            retriever=mock_retriever,
            generator=fallback_gen,
            cfg={"rag": {"top_k": 2}},
        )

        response = pipeline.ask("How does LoRA adapt models?", top_k=2)

        assert response.query == "How does LoRA adapt models?"
        assert len(response.sources) == 2
        assert response.sources[0].arxiv_id == "2106.09685"
        assert response.sources[1].arxiv_id == "2305.14314"
        assert response.latency_seconds >= 0.0
        assert "2106.09685" in response.answer or "2305.14314" in response.answer
