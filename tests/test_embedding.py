"""
tests/test_embedding.py
-----------------------
Unit tests for embedder caching, query prefixing, and array formatting.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.embedding.embedder import Embedder, _compute_cache_key, get_embedder


class TestEmbedder:
    def test_cache_key_deterministic(self) -> None:
        key1 = _compute_cache_key("minilm", "Test sentence for embedding.")
        key2 = _compute_cache_key("minilm", "Test sentence for embedding.")
        key3 = _compute_cache_key("bge_large", "Test sentence for embedding.")
        assert key1 == key2
        assert key1 != key3

    def test_embed_documents_caching(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cache_dir = tmp_path / "emb_cache"
        cfg = {
            "embedding": {
                "models": {
                    "minilm": {
                        "name": "mock-model",
                        "query_prefix": "",
                        "batch_size": 16,
                        "normalize": True,
                    }
                },
                "cache_dir": str(cache_dir),
            }
        }

        embedder = Embedder("minilm", cfg=cfg, use_cache=True)

        # Mock the underlying model
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array(
            [[0.5, 0.5, 0.5, 0.5], [0.1, 0.2, 0.3, 0.4]], dtype=np.float32
        )
        embedder._model = mock_model
        embedder._dim = 4

        texts = ["Text chunk 1", "Text chunk 2"]

        # First call: cache miss, invokes model
        vecs1 = embedder.embed_documents(texts)
        assert vecs1.shape == (2, 4)
        assert mock_model.encode.call_count == 1

        # Second call: cache hit, should NOT invoke model
        mock_model.encode.reset_mock()
        vecs2 = embedder.embed_documents(texts)
        assert vecs2.shape == (2, 4)
        assert mock_model.encode.call_count == 0
        np.testing.assert_allclose(vecs1, vecs2)

    def test_query_prefix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = {
            "embedding": {
                "models": {
                    "bge_large": {
                        "name": "BAAI/bge-large-en-v1.5",
                        "query_prefix": "Represent this sentence: ",
                        "batch_size": 16,
                        "normalize": True,
                    }
                },
                "cache_dir": "data/embedding_cache",
            }
        }

        embedder = Embedder("bge_large", cfg=cfg, use_cache=False)
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
        embedder._model = mock_model
        embedder._dim = 4

        vec = embedder.embed_query("How does LoRA work?")
        assert vec.shape == (4,)
        mock_model.encode.assert_called_once_with(
            ["Represent this sentence: How does LoRA work?"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
