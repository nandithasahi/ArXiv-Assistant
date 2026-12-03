"""
tests/test_vectorstore.py
-------------------------
Unit tests for FAISS and NumPy vector stores, search ranking, and index building.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.vectorstore.build import build_index
from src.vectorstore.store import (
    FAISSVectorStore,
    NumpyVectorStore,
    _FAISS_AVAILABLE,
    create_vector_store,
)


@pytest.fixture
def sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "paper1_0001",
            "arxiv_id": "2106.09685",
            "title": "LoRA: Low-Rank Adaptation of Large Language Models",
            "section": "method",
            "chunk_index": 0,
            "text": "LoRA freezes weights and injects trainable rank decomposition matrices.",
            "token_count": 12,
            "metadata": {"strategy": "section_aware"},
        },
        {
            "chunk_id": "paper2_0001",
            "arxiv_id": "2305.14314",
            "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
            "section": "method",
            "chunk_index": 0,
            "text": "QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained model.",
            "token_count": 14,
            "metadata": {"strategy": "section_aware"},
        },
    ]


@pytest.fixture
def sample_embeddings() -> np.ndarray:
    # 2 normalized vectors of dim 4
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    return np.vstack([v1, v2])


class TestNumpyVectorStore:
    def test_add_and_search(self, sample_chunks: list[dict], sample_embeddings: np.ndarray) -> None:
        store = NumpyVectorStore(dimension=4)
        store.add(sample_chunks, sample_embeddings)

        # Query vector identical to chunk 0
        q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = store.search(q_vec, top_k=2)

        assert len(results) == 2
        assert results[0]["chunk"]["chunk_id"] == "paper1_0001"
        assert pytest.approx(results[0]["score"], rel=1e-3) == 1.0
        assert results[0]["rank"] == 1

    def test_save_and_load(
        self,
        tmp_path: Path,
        sample_chunks: list[dict],
        sample_embeddings: np.ndarray,
    ) -> None:
        index_dir = tmp_path / "numpy_idx"
        store = NumpyVectorStore(dimension=4)
        store.add(sample_chunks, sample_embeddings)
        store.save(index_dir)

        loaded_store = NumpyVectorStore(dimension=4)
        loaded_store.load(index_dir)

        q_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        results = loaded_store.search(q_vec, top_k=1)
        assert results[0]["chunk"]["chunk_id"] == "paper2_0001"


class TestFAISSVectorStore:
    def test_faiss_add_and_search(
        self,
        sample_chunks: list[dict],
        sample_embeddings: np.ndarray,
    ) -> None:
        if not _FAISS_AVAILABLE:
            pytest.skip("FAISS not installed")

        store = FAISSVectorStore(dimension=4)
        store.add(sample_chunks, sample_embeddings)

        q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = store.search(q_vec, top_k=1)
        assert len(results) == 1
        assert results[0]["chunk"]["chunk_id"] == "paper1_0001"
        assert pytest.approx(results[0]["score"], rel=1e-3) == 1.0

    def test_faiss_save_and_load(
        self,
        tmp_path: Path,
        sample_chunks: list[dict],
        sample_embeddings: np.ndarray,
    ) -> None:
        if not _FAISS_AVAILABLE:
            pytest.skip("FAISS not installed")

        index_dir = tmp_path / "faiss_idx"
        store = FAISSVectorStore(dimension=4)
        store.add(sample_chunks, sample_embeddings)
        store.save(index_dir)

        loaded_store = FAISSVectorStore(dimension=4)
        loaded_store.load(index_dir)

        q_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        results = loaded_store.search(q_vec, top_k=1)
        assert results[0]["chunk"]["chunk_id"] == "paper2_0001"


class TestBuildIndex:
    def test_build_index_pipeline(
        self,
        tmp_path: Path,
        sample_chunks: list[dict],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        chunks_dir = tmp_path / "chunks"
        indexes_dir = tmp_path / "indexes"
        chunks_dir.mkdir()
        indexes_dir.mkdir()

        # Write chunk file
        chunk_file = chunks_dir / "section_aware_chunks.jsonl"
        with chunk_file.open("w", encoding="utf-8") as fh:
            for c in sample_chunks:
                fh.write(json.dumps(c) + "\n")

        # Mock embedder
        mock_embedder = MagicMock()
        mock_embedder.dimension = 4
        mock_embedder.embed_documents.return_value = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
        )

        monkeypatch.setattr(
            "src.vectorstore.build.get_embedder",
            lambda *args, **kwargs: mock_embedder,
        )

        cfg = {
            "paths": {
                "chunks_dir": str(chunks_dir),
                "indexes_dir": str(indexes_dir),
                "parsed_dir": str(tmp_path / "parsed"),
            },
            "vectorstore": {"backend": "numpy"},
            "embedding": {"models": {"minilm": {}}},
        }

        out_dir = build_index(chunker="section_aware", embedder_key="minilm", cfg=cfg)
        assert out_dir.exists()
        assert (out_dir / "metadata.json").exists()
        assert (out_dir / "build_summary.json").exists()
