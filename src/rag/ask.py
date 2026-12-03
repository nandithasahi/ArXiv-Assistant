"""
src/rag/ask.py
--------------
CLI interface for querying the arXiv RAG research assistant.

Usage:
  python -m src.rag.ask "How does QLoRA reduce memory?"
  python -m src.rag.ask "What is the rank parameter in LoRA?" --hybrid --k 3
"""
from __future__ import annotations

import argparse
import sys

from src.rag.pipeline import RAGPipeline
from src.utils.config import load_config, setup_logging


def main() -> None:
    setup_logging(level="WARNING")
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Query the arXiv PEFT Research Assistant")
    parser.add_argument("query", type=str, help="Research question about PEFT/LoRA/etc.")
    parser.add_argument(
        "--index",
        type=str,
        default="section_aware_minilm",
        help="Index name in data/indexes/ (default: section_aware_minilm)",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Use hybrid retrieval (Dense + BM25 with RRF)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Apply cross-encoder reranking over retrieved candidates",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)",
    )
    args = parser.parse_args()

    try:
        pipeline = RAGPipeline(
            index_name=args.index,
            hybrid=args.hybrid,
            rerank=args.rerank,
            cfg=cfg,
        )
    except FileNotFoundError as e:
        print(f"\n[Error] {e}")
        print("Please run Stage 2 index build first:")
        print("  python -m src.vectorstore.build --chunker section_aware --embedder minilm\n")
        sys.exit(1)

    print(f"\nQuerying: {args.query}")
    print("=" * 60)
    response = pipeline.ask(args.query, top_k=args.k)

    print("\nAnswer:")
    print("-" * 60)
    print(response.answer)
    print("-" * 60)

    print(f"\nSources Cited ({len(response.sources)} retrieved in {response.latency_seconds:.3f}s):")
    for s in response.sources:
        print(f"  [{s.rank}] [{s.arxiv_id}] {s.title} (Section: {s.section}, Score: {s.score})")
        print(f"      Snippet: {s.text_snippet[:150]}...")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
