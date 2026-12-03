"""
src/agent/langgraph_workflow.py
-------------------------------
Self-corrective RAG workflow using LangGraph:
  1. Retrieve: Fetches top-k passages for user question.
  2. Grade: Verifies relevance of retrieved passages to avoid hallucinations.
  3. Rewrite (Conditional): Expands query if documents are low-confidence.
  4. Generate: Synthesizes final grounded answer citing [arxiv_id].

CLI:
  python -m src.agent.langgraph_workflow "Explain the difference between LoRA and Prefix Tuning"
"""
from __future__ import annotations

import argparse
import logging
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agent.tools import compare_papers, paper_metadata, qlora_rewrite_query
from src.rag.generator import LLMGenerator, get_generator
from src.rag.pipeline import format_context_prompt
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    query: str
    selected_tool: str
    tool_output: str
    documents: list[dict[str, Any]]
    needs_rewrite: bool
    retry_count: int
    answer: str


class LangGraphRAG:
    """State graph orchestrator for tool-routed, self-corrective RAG."""

    def __init__(
        self,
        generator: LLMGenerator | None = None,
        cfg: dict[str, Any] | None = None,
        index_name: str = "section_aware_minilm",
        rerank: bool | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.generator = generator or get_generator(self.cfg)
        self.index_name = index_name
        self.rerank = rerank
        self.workflow = self._build_graph()

    def _route_tool_node(self, state: AgentState) -> dict[str, Any]:
        """Node 0: Route query to paper_search, compare_papers, or paper_metadata."""
        q = state["query"]
        arxiv_ids = re.findall(r"\b[0-9]{4}\.[0-9]{4,5}\b", q)
        q_lower = q.lower()

        if len(arxiv_ids) >= 2 and any(k in q_lower for k in ("compare", "vs", "difference")):
            tool = "compare_papers"
        elif len(arxiv_ids) == 1 and any(k in q_lower for k in ("metadata", "author", "abstract", "published")):
            tool = "paper_metadata"
        else:
            tool = "paper_search"

        logger.info("LangGraph [Route]: Selected tool = '%s'", tool)
        return {"selected_tool": tool}

    def _route_after_start(self, state: AgentState) -> str:
        return state.get("selected_tool", "paper_search")

    def _metadata_node(self, state: AgentState) -> dict[str, Any]:
        """Direct metadata lookup node for single-paper metadata queries."""
        arxiv_ids = re.findall(r"\b[0-9]{4}\.[0-9]{4,5}\b", state["query"])
        output = paper_metadata(arxiv_ids[0], cfg=self.cfg) if arxiv_ids else ""
        return {"tool_output": output}

    def _compare_node(self, state: AgentState) -> dict[str, Any]:
        """Direct comparison node for two arXiv IDs."""
        arxiv_ids = re.findall(r"\b[0-9]{4}\.[0-9]{4,5}\b", state["query"])
        output = compare_papers(arxiv_ids[0], arxiv_ids[1], cfg=self.cfg) if len(arxiv_ids) >= 2 else ""
        return {"tool_output": output}

    def _retrieve_node(self, state: AgentState) -> dict[str, Any]:
        """Node 1: Retrieve documents (hybrid BM25+dense + optional cross-encoder reranking)."""
        q = state["query"]
        logger.info("LangGraph [Retrieve]: Query = '%s'", q)
        from src.rag.retriever import load_retriever

        retriever = load_retriever(
            index_name=self.index_name,
            hybrid=True,
            rerank=self.rerank,
            cfg=self.cfg,
        )
        results = retriever.retrieve(q, top_k=5)
        return {"documents": results}

    def _grade_node(self, state: AgentState) -> dict[str, Any]:
        """Node 2: Grade relevance of retrieved documents."""
        docs = state.get("documents", [])
        q = state.get("query", "").lower()

        if not docs:
            logger.info("LangGraph [Grade]: No documents retrieved. Triggering rewrite.")
            return {"needs_rewrite": True}

        q_tokens = [w for w in q.split() if len(w) > 3]
        matches = 0
        for item in docs:
            text = item.get("chunk", {}).get("text", "").lower()
            if any(t in text for t in q_tokens):
                matches += 1

        needs_rewrite = matches == 0 and state.get("retry_count", 0) < 1
        logger.info("LangGraph [Grade]: Document relevance match=%d/%d, rewrite=%s", matches, len(docs), needs_rewrite)
        return {"needs_rewrite": needs_rewrite}

    def _rewrite_node(self, state: AgentState) -> dict[str, Any]:
        """Node 3: Rewrite query via QLoRA rewriter (or heuristic fallback)."""
        q = state["query"]
        new_q = qlora_rewrite_query(q, cfg=self.cfg)
        if new_q == q:
            new_q = f"{q} methodology"
        logger.info("LangGraph [Rewrite]: '%s' -> '%s'", q, new_q)
        return {
            "query": new_q,
            "retry_count": state.get("retry_count", 0) + 1,
            "needs_rewrite": False,
        }

    def _generate_node(self, state: AgentState) -> dict[str, Any]:
        """Node 4: Synthesize final answer from retrieved chunks or routed tool output."""
        q = state["query"]
        docs = state.get("documents", [])
        tool_output = state.get("tool_output", "")

        if tool_output and not docs:
            prompt = (
                f"Tool Output:\n{tool_output}\n\n"
                f"Question: {q}\n\n"
                "Answer accurately based on the tool output above and cite [arxiv_id]."
            )
        else:
            logger.info("LangGraph [Generate]: Synthesizing answer with %d docs", len(docs))
            prompt = format_context_prompt(q, docs)

        answer = self.generator.generate(
            prompt=prompt,
            system_prompt="You are a research assistant. Answer accurately based on the context and cite [arxiv_id].",
        )
        return {"answer": answer}

    def _route_after_grade(self, state: AgentState) -> str:
        """Conditional routing: rewrite query or generate answer."""
        if state.get("needs_rewrite", False) and state.get("retry_count", 0) < 1:
            return "rewrite"
        return "generate"

    def _build_graph(self) -> Any:
        workflow = StateGraph(AgentState)

        workflow.add_node("route", self._route_tool_node)
        workflow.add_node("paper_metadata", self._metadata_node)
        workflow.add_node("compare_papers", self._compare_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("grade", self._grade_node)
        workflow.add_node("rewrite", self._rewrite_node)
        workflow.add_node("generate", self._generate_node)

        workflow.add_edge(START, "route")
        workflow.add_conditional_edges(
            "route",
            self._route_after_start,
            {
                "paper_search": "retrieve",
                "paper_metadata": "paper_metadata",
                "compare_papers": "compare_papers",
            },
        )
        workflow.add_edge("paper_metadata", "generate")
        workflow.add_edge("compare_papers", "generate")
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges(
            "grade",
            self._route_after_grade,
            {"rewrite": "rewrite", "generate": "generate"},
        )
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def run(self, query: str) -> dict[str, Any]:
        initial_state: AgentState = {
            "query": query,
            "selected_tool": "paper_search",
            "tool_output": "",
            "documents": [],
            "needs_rewrite": False,
            "retry_count": 0,
            "answer": "",
        }
        return self.workflow.invoke(initial_state)


def main() -> None:
    setup_logging(level="INFO")
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Run LangGraph self-corrective RAG agent")
    parser.add_argument("query", type=str, help="Research question")
    args = parser.parse_args()

    graph_rag = LangGraphRAG(cfg=cfg)
    result = graph_rag.run(args.query)

    print("\n" + "=" * 60)
    print("LANGGRAPH AGENT RESULT:")
    print("-" * 60)
    print(f"Final Query  : {result.get('query')}")
    print(f"Retries      : {result.get('retry_count')}")
    print(f"Docs Used    : {len(result.get('documents', []))}")
    print("\nAnswer:")
    print("-" * 60)
    print(result.get("answer"))
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
