"""
src/rag/pipeline.py
-------------------
End-to-end RAG pipeline coordinating retrieval, context formatting,
prompting with citation rules, generation, and response structuring.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from src.rag.generator import LLMGenerator, get_generator
from src.rag.retriever import DenseRetriever, HybridRetriever, RerankingRetriever, load_retriever
from src.utils.config import load_config

logger = logging.getLogger(__name__)


@dataclass
class SourceCitation:
    arxiv_id: str
    title: str
    section: str
    score: float
    rank: int
    text_snippet: str
    full_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResponse:
    query: str
    answer: str
    sources: list[SourceCitation]
    latency_seconds: float
    retrieval_count: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sources"] = [s.to_dict() if isinstance(s, SourceCitation) else s for s in self.sources]
        return d


def format_context_prompt(query: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Format prompt with explicit citation instructions and numbered sources."""
    context_blocks = []
    for i, res in enumerate(retrieved_chunks, start=1):
        chunk = res.get("chunk", {})
        arxiv_id = chunk.get("arxiv_id", "unknown")
        title = chunk.get("title", "")
        section = chunk.get("section", "")
        text = chunk.get("text", "")

        header = f"[{arxiv_id}] {title} (Section: {section})"
        context_blocks.append(f"--- Document {i}: {header} ---\n{text}")

    context_str = "\n\n".join(context_blocks)
    prompt = (
        f"Context papers:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Instructions:\n"
        "Answer the question directly and accurately based ONLY on the context above.\n"
        "Cite the relevant papers inline using their arXiv ID in brackets (e.g. [2106.09685]).\n"
        "If the answer cannot be determined from the context, state 'not found in context'."
    )
    return prompt


class RAGPipeline:
    """End-to-end RAG pipeline."""

    def __init__(
        self,
        retriever: DenseRetriever | HybridRetriever | RerankingRetriever | None = None,
        generator: LLMGenerator | None = None,
        cfg: dict[str, Any] | None = None,
        index_name: str = "section_aware_minilm",
        hybrid: bool = False,
        rerank: bool | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.retriever = retriever or load_retriever(
            index_name=index_name, hybrid=hybrid, rerank=rerank, cfg=self.cfg
        )
        self.generator = generator or get_generator(cfg=self.cfg)

        rag_cfg = self.cfg.get("rag", {})
        self.top_k = rag_cfg.get("top_k", 5)
        self.system_prompt = rag_cfg.get(
            "system_prompt",
            "You are a research assistant specializing in efficient fine-tuning of large language models. Answer ONLY from the provided context. Cite sources using [arxiv_id] inline.",
        )

    def ask(self, query: str, top_k: int | None = None) -> RAGResponse:
        """Run retrieval and generation for user query."""
        k = top_k or self.top_k
        t0 = time.time()

        # 1. Retrieval
        retrieved = self.retriever.retrieve(query, top_k=k)

        # 2. Format Prompt
        prompt = format_context_prompt(query, retrieved)

        # 3. Generation
        answer = self.generator.generate(prompt=prompt, system_prompt=self.system_prompt)

        latency = time.time() - t0

        # 4. Format Sources
        sources: list[SourceCitation] = []
        for item in retrieved:
            chunk = item.get("chunk", {})
            raw_text = chunk.get("text", "")
            snippet = raw_text[:250] + "..." if len(raw_text) > 250 else raw_text

            sources.append(
                SourceCitation(
                    arxiv_id=chunk.get("arxiv_id", "unknown"),
                    title=chunk.get("title", "Unknown"),
                    section=chunk.get("section", "unknown"),
                    score=round(item.get("score", 0.0), 4),
                    rank=item.get("rank", 0),
                    text_snippet=snippet,
                    full_text=raw_text,
                )
            )

        return RAGResponse(
            query=query,
            answer=answer,
            sources=sources,
            latency_seconds=round(latency, 3),
            retrieval_count=len(sources),
        )
