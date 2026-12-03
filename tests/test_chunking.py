"""
tests/test_chunking.py
----------------------
Unit and smoke tests for naive and section-aware chunking.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.chunking.chunker import (
    Tokenizer,
    chunk_all_papers,
    chunk_text_tokens,
    naive_chunk_paper,
    section_aware_chunk_paper,
)


@pytest.fixture
def sample_paper() -> dict:
    return {
        "arxiv_id": "2106.09685",
        "title": "LoRA: Low-Rank Adaptation of Large Language Models",
        "published": "2021-06-17",
        "sections": [
            {
                "name": "abstract",
                "page_start": 1,
                "text": "An important paradigm of natural language processing consists of large-scale pre-training on general domain data and adaptation to particular tasks or domains. We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture.",
            },
            {
                "name": "method",
                "page_start": 2,
                "text": "We take an approach inspired by the intrinsic dimension hypothesis: the parameter updates during adaptation have a low intrinsic dimension. Specifically, for a pre-trained weight matrix W, we constrain its update by representing it with a low-rank decomposition W0 + BA, where B in R^{d x r} and A in R^{r x k}, with the rank r << min(d, k).",
            },
            {
                "name": "experiments",
                "page_start": 4,
                "text": "We evaluate LoRA on RoBERTa, DeBERTa, and GPT-2, and compare it with fine-tuning, adapter tuning, and prefix tuning. LoRA performs on par or better than full fine-tuning despite having 10,000x fewer trainable parameters.",
            },
        ],
    }


class TestTokenizer:
    def test_encode_decode_tokens(self) -> None:
        tok = Tokenizer()
        text = "Efficient fine-tuning of large language models using LoRA."
        tokens = tok.encode(text)
        assert len(tokens) > 0
        assert tok.count_tokens(text) == len(tokens)


class TestChunking:
    def test_small_text_single_chunk(self) -> None:
        text = "Short sentence."
        chunks = chunk_text_tokens(text, max_chunk_size=50, chunk_overlap=10)
        assert len(chunks) == 1
        assert chunks[0][0] == "Short sentence."

    def test_sliding_window_overlap(self) -> None:
        tok = Tokenizer()
        # Create text with ~30 tokens
        words = [f"word{i}" for i in range(30)]
        text = " ".join(words)
        chunks = chunk_text_tokens(text, max_chunk_size=15, chunk_overlap=5, tokenizer=tok)
        assert len(chunks) > 1
        # Ensure non-empty
        for ctext, count in chunks:
            assert count <= 15
            assert len(ctext) > 0

    def test_naive_chunking(self, sample_paper: dict) -> None:
        chunks = naive_chunk_paper(sample_paper, chunk_size=40, chunk_overlap=10)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.arxiv_id == "2106.09685"
            assert c.section == "all"
            assert c.metadata["strategy"] == "naive"

    def test_section_aware_preserves_sections(self, sample_paper: dict) -> None:
        chunks = section_aware_chunk_paper(
            sample_paper,
            max_chunk_size=60,
            chunk_overlap=10,
            prepend_title_section=True,
        )
        assert len(chunks) >= 3
        sections_found = {c.section for c in chunks}
        assert "abstract" in sections_found
        assert "method" in sections_found
        assert "experiments" in sections_found

        # Verify title and section are prepended to text
        for c in chunks:
            assert sample_paper["title"] in c.text
            assert c.section.title() in c.text or c.section in c.text
            assert c.metadata["strategy"] == "section_aware"

    def test_chunk_all_papers_smoke(self, tmp_path: Path, sample_paper: dict) -> None:
        parsed_dir = tmp_path / "parsed"
        chunks_dir = tmp_path / "chunks"
        parsed_dir.mkdir()
        chunks_dir.mkdir()

        # Write sample paper
        pfile = parsed_dir / f"{sample_paper['arxiv_id']}.json"
        with pfile.open("w", encoding="utf-8") as fh:
            json.dump(sample_paper, fh)

        cfg = {
            "paths": {
                "parsed_dir": str(parsed_dir),
                "chunks_dir": str(chunks_dir),
            },
            "chunking": {
                "naive": {"chunk_size": 100, "chunk_overlap": 10},
                "section_aware": {
                    "max_chunk_size": 100,
                    "chunk_overlap": 10,
                    "prepend_title_section": True,
                },
            },
        }

        # Run section-aware
        sec_chunks = chunk_all_papers(cfg, strategy="section_aware")
        assert len(sec_chunks) >= 3
        assert (chunks_dir / "section_aware_chunks.jsonl").exists()

        # Run naive
        naive_chunks = chunk_all_papers(cfg, strategy="naive")
        assert len(naive_chunks) >= 1
        assert (chunks_dir / "naive_chunks.jsonl").exists()
