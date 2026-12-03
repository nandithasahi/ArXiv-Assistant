"""
tests/test_agent.py
-------------------
Unit tests for Stage 5: agent tools, ReAct reasoning loop, and LangGraph workflow.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.agent.langgraph_workflow import LangGraphRAG
from src.agent.react_loop import ReActAgent, _parse_react_response
from src.agent.tools import compare_papers, paper_metadata, qlora_rewrite_query, query_rewriter
from src.rag.generator import FallbackGenerator


class TestAgentTools:
    def test_query_rewriter(self) -> None:
        sub_q = query_rewriter("Compare LoRA and QLoRA for fine-tuning")
        assert len(sub_q) >= 2
        assert any("lora" in q.lower() for q in sub_q)
        assert any("qlora" in q.lower() for q in sub_q)

    def test_paper_metadata_lookup(self, tmp_path: Path) -> None:
        meta_file = tmp_path / "metadata.jsonl"
        with meta_file.open("w", encoding="utf-8") as fh:
            fh.write(
                json.dumps({
                    "arxiv_id": "2106.09685",
                    "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                    "authors": ["Edward J. Hu", "Yelong Shen"],
                    "published": "2021-06-17",
                    "abstract": "We propose Low-Rank Adaptation...",
                    "categories": ["cs.CL"],
                })
                + "\n"
            )

        cfg = {"paths": {"metadata_file": str(meta_file)}}
        # Clear lru_cache
        from src.agent.tools import _load_metadata_index

        _load_metadata_index.cache_clear()

        info = paper_metadata("2106.09685", cfg=cfg)
        assert "LoRA: Low-Rank Adaptation" in info
        assert "Edward J. Hu" in info


class TestReActAgent:
    def test_parse_react_response(self) -> None:
        text = (
            "Thought: I should search for the LoRA paper.\n"
            "Action: paper_search\n"
            "Action Input: LoRA low-rank adaptation\n"
        )
        thought, action, action_input = _parse_react_response(text)
        assert "I should search for the LoRA paper" in thought
        assert action == "paper_search"
        assert action_input == "LoRA low-rank adaptation"

    def test_react_loop_end_to_end(self, tmp_path: Path) -> None:
        traces_file = tmp_path / "traces.jsonl"
        cfg = {
            "agent": {"max_steps": 4, "traces_file": str(traces_file)},
            "paths": {"metadata_file": "data/raw/metadata.jsonl", "parsed_dir": "data/parsed"},
        }

        agent = ReActAgent(generator=FallbackGenerator(), cfg=cfg, max_steps=4)
        trace = agent.run("Compare LoRA and QLoRA")

        assert trace.query == "Compare LoRA and QLoRA"
        assert trace.total_steps >= 2
        assert len(trace.final_answer) > 0
        assert traces_file.exists()


class TestLangGraphWorkflow:
    def test_langgraph_route(self) -> None:
        graph_rag = LangGraphRAG(generator=FallbackGenerator())

        # Test needs_rewrite route
        state_need_rewrite = {"needs_rewrite": True, "retry_count": 0}
        assert graph_rag._route_after_grade(state_need_rewrite) == "rewrite"

        # Test proceed to generate
        state_ok = {"needs_rewrite": False, "retry_count": 0}
        assert graph_rag._route_after_grade(state_ok) == "generate"

    def test_langgraph_tool_routing(self) -> None:
        graph_rag = LangGraphRAG(generator=FallbackGenerator())

        assert graph_rag._route_tool_node({"query": "Compare 2106.09685 and 2305.14314"})["selected_tool"] == "compare_papers"
        assert graph_rag._route_tool_node({"query": "Show metadata and authors for 2106.09685"})["selected_tool"] == "paper_metadata"
        assert graph_rag._route_tool_node({"query": "How does Double Quantization save memory?"})["selected_tool"] == "paper_search"

    def test_qlora_rewrite_fallback(self) -> None:
        rewritten = qlora_rewrite_query("Compare LoRA and QLoRA", cfg={"agent": {"use_query_rewriter": False}})
        assert "lora" in rewritten.lower()
