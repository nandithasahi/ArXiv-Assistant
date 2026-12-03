"""
tests/test_eval.py
------------------
Unit tests for evaluation metrics (Hit-Rate, Precision, Recall, MRR, nDCG, Citation F1, Faithfulness)
and leaderboard updater.
"""
from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.eval.generation_metrics import (
    compute_citation_metrics,
    compute_faithfulness,
    compute_token_f1,
    extract_citations,
)
from src.eval.retrieval_metrics import (
    compute_retrieval_metrics,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.eval.run_eval import run_evaluation, update_leaderboard
from src.rag.pipeline import RAGResponse, SourceCitation


class TestRetrievalMetrics:
    def test_hit_rate_at_k(self) -> None:
        ret = ["docA", "docB", "docC"]
        assert hit_rate_at_k(ret, ["docB"], k=2) == 1.0
        assert hit_rate_at_k(ret, ["docC"], k=2) == 0.0

    def test_precision_at_k(self) -> None:
        ret = ["docA", "docB", "docC", "docD"]
        assert precision_at_k(ret, ["docA", "docB"], k=4) == 0.5
        assert precision_at_k(ret, ["docA", "docB"], k=2) == 1.0

    def test_recall_at_k(self) -> None:
        ret = ["docA", "docB"]
        assert recall_at_k(ret, ["docA", "docB", "docC"], k=2) == pytest.approx(2 / 3)

    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank(["docA", "docB", "docC"], ["docB"]) == 0.5
        assert reciprocal_rank(["docA", "docB"], ["docZ"]) == 0.0

    def test_ndcg_at_k(self) -> None:
        ret = ["docA", "docB", "docC"]
        # Perfect ranking
        assert ndcg_at_k(ret, ["docA"], k=3) == 1.0
        # Second position
        assert 0.0 < ndcg_at_k(ret, ["docB"], k=3) < 1.0
        # Duplicate chunks from same paper stay bounded <= 1.0
        assert ndcg_at_k(["docA", "docA", "docA"], ["docA"], k=3) == 1.0

    def test_compute_retrieval_metrics_aggregate(self) -> None:
        all_ret = [["d1", "d2"], ["d2", "d3"]]
        all_rel = [["d1"], ["d3"]]
        metrics = compute_retrieval_metrics(all_ret, all_rel, k_values=[1, 2])
        assert "hit_rate@1" in metrics
        assert "hit_rate@2" in metrics
        assert "mrr" in metrics
        assert metrics["hit_rate@1"] == 0.5
        assert metrics["hit_rate@2"] == 1.0


class TestGenerationMetrics:
    def test_extract_citations(self) -> None:
        text = "LoRA [2106.09685] and QLoRA [2305.14314] are efficient."
        cites = extract_citations(text)
        assert cites == ["2106.09685", "2305.14314"]

    def test_citation_metrics(self) -> None:
        text = "As shown in [2106.09685] and [9999.99999]."
        metrics = compute_citation_metrics(text, ["2106.09685"])
        assert metrics["citation_precision"] == 0.5
        assert metrics["citation_recall"] == 1.0
        assert metrics["citation_f1"] == pytest.approx(0.6667, abs=1e-3)

    def test_token_f1(self) -> None:
        pred = "Low rank adaptation of language models"
        truth = "Low rank adaptation for models"
        f1 = compute_token_f1(pred, truth)
        assert f1 > 0.7

    def test_faithfulness(self) -> None:
        answer = "Quantization reduces memory footprint."
        context = ["Quantization reduces memory footprint of neural networks."]
        faith = compute_faithfulness(answer, context)
        assert faith == 1.0


class TestEvalRunner:
    def test_run_eval_smoke(self, tmp_path: Path) -> None:
        mock_pipeline = MagicMock()
        mock_pipeline.ask.return_value = RAGResponse(
            query="What is LoRA?",
            answer="LoRA decomposes weight updates [2106.09685].",
            sources=[
                SourceCitation(
                    arxiv_id="2106.09685",
                    title="LoRA",
                    section="method",
                    score=0.95,
                    rank=1,
                    text_snippet="LoRA decomposes weight updates into rank decomposition matrices.",
                )
            ],
            latency_seconds=0.1,
            retrieval_count=1,
        )

        eval_set = [
            {
                "question_id": "q1",
                "question": "What is LoRA?",
                "ground_truth_answer": "LoRA uses low rank matrices.",
                "relevant_arxiv_ids": ["2106.09685"],
            }
        ]

        metrics, traces = run_evaluation(mock_pipeline, eval_set, top_k=1)
        assert metrics["hit_rate@1"] == 1.0
        assert metrics["faithfulness"] > 0.0
        assert len(traces) == 1

        # Test leaderboard updater
        csv_file = tmp_path / "leaderboard.csv"
        update_leaderboard(csv_file, "test_run", metrics)
        assert csv_file.exists()

        with csv_file.open("r", encoding="utf-8") as fh:
            reader = list(csv.DictReader(fh))
            assert len(reader) == 1
            assert reader[0]["config"] == "test_run"
