"""
src/eval/run_eval.py
--------------------
Automated evaluation runner comparing retrieval & generation configurations:
  - Computes Precision@k, HitRate@k, MRR, nDCG@k
  - Computes Faithfulness, Citation Accuracy, Token F1, and Latency
  - Appends results to results/leaderboard.csv
  - Saves full trace outputs to results/eval_{config_name}.json

CLI:
  python -m src.eval.run_eval --index section_aware_minilm --run section_minilm
  python -m src.eval.run_eval --index section_aware_minilm --hybrid --run section_hybrid
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

from src.eval.generation_metrics import (
    compute_citation_metrics,
    compute_faithfulness,
    compute_ragas_faithfulness,
    compute_token_f1,
)
from src.eval.retrieval_metrics import compute_retrieval_metrics
from src.rag.pipeline import RAGPipeline
from src.utils.config import load_config, setup_logging

logger = logging.getLogger(__name__)


def load_eval_set(eval_file: Path) -> list[dict[str, Any]]:
    """Load evaluation QA records."""
    if not eval_file.exists():
        raise FileNotFoundError(f"Eval set file not found: {eval_file}")
    records = []
    with eval_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def run_evaluation(
    pipeline: RAGPipeline,
    eval_set: list[dict[str, Any]],
    k_values: list[int] = [1, 3, 5, 10],
    top_k: int = 5,
    use_ragas: bool = False,
    ragas_judge_model: str = "gemini-2.0-flash",
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Run full evaluation suite over the eval_set."""
    all_retrieved_ids: list[list[str]] = []
    all_relevant_ids: list[list[str]] = []
    query_traces: list[dict[str, Any]] = []
    all_questions: list[str] = []
    all_answers: list[str] = []
    all_contexts: list[list[str]] = []

    total_faithfulness = 0.0
    total_token_f1 = 0.0
    total_citation_f1 = 0.0
    total_latency = 0.0

    n = len(eval_set)

    for item in eval_set:
        qid = item["question_id"]
        q = item["question"]
        gt = item.get("ground_truth_answer", "")
        rel_ids = item.get("relevant_arxiv_ids", [])

        # Execute query through pipeline
        t0 = time.time()
        resp = pipeline.ask(q, top_k=top_k)
        elapsed = time.time() - t0
        total_latency += elapsed

        retrieved_ids = [s.arxiv_id for s in resp.sources]
        all_retrieved_ids.append(retrieved_ids)
        all_relevant_ids.append(rel_ids)

        context_texts = [s.full_text or s.text_snippet for s in resp.sources]
        all_questions.append(q)
        all_answers.append(resp.answer)
        all_contexts.append(context_texts)

        faith = compute_faithfulness(resp.answer, context_texts)
        f1 = compute_token_f1(resp.answer, gt)
        cite_metrics = compute_citation_metrics(resp.answer, rel_ids)

        total_faithfulness += faith
        total_token_f1 += f1
        total_citation_f1 += cite_metrics.get("citation_f1", 0.0)

        query_traces.append({
            "question_id": qid,
            "question": q,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": rel_ids,
            "answer": resp.answer,
            "ground_truth": gt,
            "faithfulness": faith,
            "token_f1": f1,
            "citation_metrics": cite_metrics,
            "latency": round(elapsed, 3),
        })

    faithfulness_method = "lexical_overlap"
    if use_ragas and n > 0:
        ragas_scores, faithfulness_method = compute_ragas_faithfulness(
            questions=all_questions,
            answers=all_answers,
            contexts=all_contexts,
            model_name=ragas_judge_model,
        )
        if faithfulness_method == "ragas" and len(ragas_scores) == n:
            total_faithfulness = sum(ragas_scores)
            for trace, score in zip(query_traces, ragas_scores):
                trace["faithfulness"] = score

    # Compute aggregate retrieval metrics
    ret_metrics = compute_retrieval_metrics(
        all_retrieved=all_retrieved_ids,
        all_relevant=all_relevant_ids,
        k_values=k_values,
    )

    avg_metrics: dict[str, Any] = {
        **ret_metrics,
        "faithfulness": round(total_faithfulness / max(n, 1), 4),
        "faithfulness_method": faithfulness_method,
        "token_f1": round(total_token_f1 / max(n, 1), 4),
        "citation_f1": round(total_citation_f1 / max(n, 1), 4),
        "avg_latency_s": round(total_latency / max(n, 1), 3),
    }

    return avg_metrics, query_traces


def update_leaderboard(
    leaderboard_csv: Path,
    run_name: str,
    metrics: dict[str, float],
) -> None:
    """Append or update a row in results/leaderboard.csv."""
    leaderboard_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config",
        "precision@5",
        "recall@5",
        "hit_rate@5",
        "mrr",
        "ndcg@5",
        "faithfulness",
        "citation_f1",
        "avg_latency_s",
    ]

    existing_rows: list[dict[str, Any]] = []
    if leaderboard_csv.exists():
        with leaderboard_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("config") != run_name:
                    existing_rows.append(row)

    new_row = {
        "config": run_name,
        "precision@5": metrics.get("precision@5", 0.0),
        "recall@5": metrics.get("recall@5", 0.0),
        "hit_rate@5": metrics.get("hit_rate@5", 0.0),
        "mrr": metrics.get("mrr", 0.0),
        "ndcg@5": metrics.get("ndcg@5", 0.0),
        "faithfulness": metrics.get("faithfulness", 0.0),
        "citation_f1": metrics.get("citation_f1", 0.0),
        "avg_latency_s": metrics.get("avg_latency_s", 0.0),
    }
    existing_rows.append(new_row)

    with leaderboard_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)

    logger.info("Updated leaderboard at %s with run '%s'", leaderboard_csv, run_name)


def main() -> None:
    setup_logging()
    cfg = load_config()

    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline on QA dataset")
    parser.add_argument(
        "--index",
        type=str,
        default="section_aware_minilm",
        help="Index name in data/indexes/",
    )
    parser.add_argument(
        "--run",
        type=str,
        default="baseline",
        help="Run identifier for leaderboard",
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Use hybrid retrieval (Dense + BM25)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Apply cross-encoder reranking",
    )
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Score faithfulness with RAGAS LLM judge (requires API key + ragas)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="top-k chunks to retrieve per question",
    )
    args = parser.parse_args()

    eval_file = Path(cfg["paths"].get("eval_dir", "data/eval")) / "eval_set.jsonl"
    eval_set = load_eval_set(eval_file)
    logger.info("Loaded %d questions from %s", len(eval_set), eval_file)

    pipeline = RAGPipeline(
        index_name=args.index,
        hybrid=args.hybrid,
        rerank=args.rerank,
        cfg=cfg,
    )

    judge_model = cfg.get("eval", {}).get("ragas_judge_model", "gemini-2.0-flash")
    metrics, traces = run_evaluation(
        pipeline=pipeline,
        eval_set=eval_set,
        top_k=args.k,
        use_ragas=args.ragas,
        ragas_judge_model=judge_model,
    )

    results_dir = Path(cfg["paths"].get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save detailed JSON traces
    trace_file = results_dir / f"eval_{args.run}.json"
    with trace_file.open("w", encoding="utf-8") as fh:
        json.dump({"run": args.run, "metrics": metrics, "traces": traces}, fh, indent=2)

    # Update CSV leaderboard
    leaderboard_csv = results_dir / "leaderboard.csv"
    update_leaderboard(leaderboard_csv, args.run, metrics)

    print("\n================== EVALUATION RESULTS ==================")
    print(f"Run: {args.run} (Index: {args.index}, Hybrid: {args.hybrid})")
    print(f"  Precision@5  : {metrics.get('precision@5', 0.0) * 100:.1f}%")
    print(f"  HitRate@5    : {metrics.get('hit_rate@5', 0.0) * 100:.1f}%")
    print(f"  MRR          : {metrics.get('mrr', 0.0):.4f}")
    print(f"  Faithfulness : {metrics.get('faithfulness', 0.0) * 100:.1f}%")
    print(f"  Citation F1  : {metrics.get('citation_f1', 0.0):.4f}")
    print(f"  Avg Latency  : {metrics.get('avg_latency_s', 0.0):.3f}s")
    print(f"Leaderboard updated: {leaderboard_csv}")
    print("========================================================\n")


if __name__ == "__main__":
    main()
