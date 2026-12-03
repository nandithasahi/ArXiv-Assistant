"""
src/chunking/chunker.py
-----------------------
Chunking strategies for parsed arXiv papers:
  1. Naive chunking: Fixed token window with sliding overlap across the entire paper text.
  2. Section-aware chunking: Chunks strictly within section boundaries, preserving section
     metadata and optionally prepending "[Paper Title] | [Section Name]\\n\\n" for contextual retrieval.

Outputs:
  data/chunks/naive_chunks.jsonl
  data/chunks/section_chunks.jsonl

CLI:
  python -m src.chunking.chunker --strategy section_aware
  python -m src.chunking.chunker --strategy naive
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

try:
    import tiktoken

    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False

from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ Tokenizer helper


class Tokenizer:
    """Token encoder/decoder with fallback if tiktoken is not installed."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoder = None
        if _TIKTOKEN_AVAILABLE:
            try:
                self._encoder = tiktoken.get_encoding(encoding_name)
            except Exception as e:
                logger.warning("Could not load tiktoken encoding %s: %s", encoding_name, e)

    def encode(self, text: str) -> list[int]:
        if self._encoder is not None:
            return self._encoder.encode(text, disallowed_special=())
        # Fallback: estimate 1 token ~= 4 characters or whitespace tokens
        return list(range(len(text.split())))

    def decode(self, tokens: list[int], original_words: list[str] | None = None) -> str:
        if self._encoder is not None:
            return self._encoder.decode(tokens)
        if original_words is not None and len(tokens) <= len(original_words):
            return " ".join(original_words[tokens[0] : tokens[-1] + 1])
        return ""

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


# ------------------------------------------------------------------ Data Schema


@dataclass
class Chunk:
    chunk_id: str
    arxiv_id: str
    title: str
    section: str
    chunk_index: int
    text: str
    token_count: int
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ Chunking Logic


def chunk_text_tokens(
    text: str,
    max_chunk_size: int = 500,
    chunk_overlap: int = 50,
    tokenizer: Tokenizer | None = None,
) -> list[tuple[str, int]]:
    """
    Split text into chunks of at most `max_chunk_size` tokens with `chunk_overlap`.
    Returns a list of (chunk_text, token_count) tuples.
    """
    if not text.strip():
        return []

    tokenizer = tokenizer or Tokenizer()

    if tokenizer._encoder is not None:
        tokens = tokenizer.encode(text)
        if len(tokens) <= max_chunk_size:
            return [(text.strip(), len(tokens))]

        step = max_chunk_size - chunk_overlap
        if step <= 0:
            step = max_chunk_size

        chunks: list[tuple[str, int]] = []
        for i in range(0, len(tokens), step):
            window_tokens = tokens[i : i + max_chunk_size]
            chunk_str = tokenizer.decode(window_tokens).strip()
            if chunk_str:
                chunks.append((chunk_str, len(window_tokens)))
            if i + max_chunk_size >= len(tokens):
                break
        return chunks
    else:
        # Fallback word-level chunking
        words = text.split()
        if len(words) <= max_chunk_size:
            return [(text.strip(), len(words))]

        step = max_chunk_size - chunk_overlap
        if step <= 0:
            step = max_chunk_size

        chunks = []
        for i in range(0, len(words), step):
            window_words = words[i : i + max_chunk_size]
            chunk_str = " ".join(window_words).strip()
            if chunk_str:
                chunks.append((chunk_str, len(window_words)))
            if i + max_chunk_size >= len(words):
                break
        return chunks


def naive_chunk_paper(
    paper_data: dict[str, Any],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    tokenizer: Tokenizer | None = None,
) -> list[Chunk]:
    """
    Naive chunking: concatenates all section texts in the paper and performs
    sliding window chunking without regard for section boundaries.
    """
    arxiv_id = paper_data.get("arxiv_id", "")
    title = paper_data.get("title", "")
    sections = paper_data.get("sections", [])

    # Concatenate all sections
    full_text = "\n\n".join(sec.get("text", "") for sec in sections if sec.get("text"))
    text_chunks = chunk_text_tokens(
        full_text,
        max_chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        tokenizer=tokenizer,
    )

    chunks: list[Chunk] = []
    for idx, (chunk_text, token_count) in enumerate(text_chunks):
        chunk_id = f"{arxiv_id}_naive_{idx:04d}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                arxiv_id=arxiv_id,
                title=title,
                section="all",
                chunk_index=idx,
                text=chunk_text,
                token_count=token_count,
                metadata={
                    "strategy": "naive",
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "chunk_index": idx,
                },
            )
        )
    return chunks


def section_aware_chunk_paper(
    paper_data: dict[str, Any],
    max_chunk_size: int = 500,
    chunk_overlap: int = 50,
    prepend_title_section: bool = True,
    tokenizer: Tokenizer | None = None,
) -> list[Chunk]:
    """
    Section-aware chunking: splits strictly within each parsed section so
    unrelated sections (e.g. Method vs References/Results) are never merged.
    Prepends '[Paper Title] | [Section Name]\\n\\n' for contextual retrieval.
    """
    tokenizer = tokenizer or Tokenizer()
    arxiv_id = paper_data.get("arxiv_id", "")
    title = paper_data.get("title", "")
    sections = paper_data.get("sections", [])

    chunks: list[Chunk] = []
    chunk_idx = 0

    for sec in sections:
        sec_name = sec.get("name", "unknown")
        sec_text = sec.get("text", "").strip()
        page_start = sec.get("page_start", 1)

        if not sec_text:
            continue

        prefix = f"{title} | {sec_name.title()}\n\n" if prepend_title_section else ""
        prefix_tokens = tokenizer.count_tokens(prefix) if prefix else 0

        # Available space for section text
        effective_chunk_size = max(50, max_chunk_size - prefix_tokens)

        sub_chunks = chunk_text_tokens(
            sec_text,
            max_chunk_size=effective_chunk_size,
            chunk_overlap=chunk_overlap,
            tokenizer=tokenizer,
        )

        for text_body, body_tokens in sub_chunks:
            full_chunk_text = f"{prefix}{text_body}"
            full_token_count = prefix_tokens + body_tokens
            chunk_id = f"{arxiv_id}_sec_{chunk_idx:04d}"

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    arxiv_id=arxiv_id,
                    title=title,
                    section=sec_name,
                    chunk_index=chunk_idx,
                    text=full_chunk_text,
                    token_count=full_token_count,
                    metadata={
                        "strategy": "section_aware",
                        "arxiv_id": arxiv_id,
                        "title": title,
                        "section": sec_name,
                        "page_start": page_start,
                        "chunk_index": chunk_idx,
                    },
                )
            )
            chunk_idx += 1

    return chunks


# ------------------------------------------------------------------ Batch processing


def chunk_all_papers(
    cfg: dict[str, Any],
    strategy: str = "section_aware",
) -> list[dict[str, Any]]:
    """
    Read all parsed papers from `paths.parsed_dir`, chunk them with `strategy`,
    and write to `paths.chunks_dir/{strategy}_chunks.jsonl`.
    """
    parsed_dir = Path(cfg["paths"]["parsed_dir"])
    chunks_dir = Path(cfg["paths"]["chunks_dir"])
    chunks_dir.mkdir(parents=True, exist_ok=True)

    out_file = chunks_dir / f"{strategy}_chunks.jsonl"
    logger.info("Starting %s chunking over papers in %s", strategy, parsed_dir)

    parsed_files = sorted(parsed_dir.glob("*.json"))
    if not parsed_files:
        logger.warning("No parsed JSON files found in %s", parsed_dir)
        return []

    tokenizer = Tokenizer()
    all_chunks: list[dict[str, Any]] = []

    c_cfg = cfg.get("chunking", {})

    if strategy == "naive":
        n_cfg = c_cfg.get("naive", {})
        c_size = n_cfg.get("chunk_size", 500)
        c_overlap = n_cfg.get("chunk_overlap", 50)
    else:
        s_cfg = c_cfg.get("section_aware", {})
        c_size = s_cfg.get("max_chunk_size", 500)
        c_overlap = s_cfg.get("chunk_overlap", 50)
        prepend = s_cfg.get("prepend_title_section", True)

    with out_file.open("w", encoding="utf-8") as out_fh:
        for pfile in parsed_files:
            try:
                with pfile.open("r", encoding="utf-8") as fh:
                    paper_data = json.load(fh)

                if strategy == "naive":
                    paper_chunks = naive_chunk_paper(
                        paper_data,
                        chunk_size=c_size,
                        chunk_overlap=c_overlap,
                        tokenizer=tokenizer,
                    )
                else:
                    paper_chunks = section_aware_chunk_paper(
                        paper_data,
                        max_chunk_size=c_size,
                        chunk_overlap=c_overlap,
                        prepend_title_section=prepend,
                        tokenizer=tokenizer,
                    )

                for chunk in paper_chunks:
                    c_dict = chunk.to_dict()
                    out_fh.write(json.dumps(c_dict, ensure_ascii=False) + "\n")
                    all_chunks.append(c_dict)

            except Exception as e:
                logger.error("Failed to chunk %s: %s", pfile.name, e)

    logger.info("Saved %d %s chunks to %s", len(all_chunks), strategy, out_file)
    return all_chunks


def main() -> None:
    setup_logging()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Chunk parsed arXiv papers")
    parser.add_argument(
        "--strategy",
        choices=["section_aware", "naive", "both"],
        default="section_aware",
        help="Chunking strategy to apply (default: section_aware)",
    )
    args = parser.parse_args()

    if args.strategy in ("section_aware", "both"):
        chunk_all_papers(cfg, strategy="section_aware")
    if args.strategy in ("naive", "both"):
        chunk_all_papers(cfg, strategy="naive")


if __name__ == "__main__":
    main()
