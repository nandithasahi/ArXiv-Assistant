"""
src/eval/retrieval_metrics.py
-----------------------------
Evaluation metrics for information retrieval in RAG:
  - Hit-Rate@k (Recall@k)
  - Precision@k
  - Mean Reciprocal Rank (MRR)
  - Normalized Discounted Cumulative Gain (nDCG@k)
"""
from __future__ import annotations

import math
from typing import Sequence


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Return 1.0 if any relevant ID is in the top-k retrieved IDs, else 0.0."""
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return 1.0 if bool(top_k_retrieved & relevant_set) else 0.0


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Fraction of the top-k retrieved IDs that are relevant."""
    if k <= 0:
        return 0.0
    top_k_retrieved = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k_retrieved if doc_id in relevant_set)
    return float(hits / k)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Fraction of relevant IDs that appear in the top-k retrieved IDs."""
    if not relevant_ids:
        return 0.0
    top_k_retrieved = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    hits = len(top_k_retrieved & relevant_set)
    return float(hits / len(relevant_set))


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> float:
    """1 / (rank of first relevant document) or 0.0 if not found (1-indexed)."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Binary nDCG@k over deduplicated retrieved document IDs (preserving rank order)."""
    if k <= 0 or not relevant_ids:
        return 0.0

    relevant_set = set(relevant_ids)
    unique_retrieved = list(dict.fromkeys(retrieved_ids))[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(unique_retrieved, start=1):
        rel = 1.0 if doc_id in relevant_set else 0.0
        dcg += rel / math.log2(rank + 1)

    # Ideal DCG: all min(len(relevant), k) items at the top
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))

    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def compute_retrieval_metrics(
    all_retrieved: Sequence[Sequence[str]],
    all_relevant: Sequence[Sequence[str]],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute aggregate retrieval metrics across queries."""
    if len(all_retrieved) != len(all_relevant):
        raise ValueError("Length mismatch between retrieved and relevant lists")

    n = len(all_retrieved)
    if n == 0:
        return {}

    metrics: dict[str, float] = {}

    for k in k_values:
        metrics[f"hit_rate@{k}"] = sum(
            hit_rate_at_k(ret, rel, k=k) for ret, rel in zip(all_retrieved, all_relevant)
        ) / n
        metrics[f"precision@{k}"] = sum(
            precision_at_k(ret, rel, k=k) for ret, rel in zip(all_retrieved, all_relevant)
        ) / n
        metrics[f"recall@{k}"] = sum(
            recall_at_k(ret, rel, k=k) for ret, rel in zip(all_retrieved, all_relevant)
        ) / n
        metrics[f"ndcg@{k}"] = sum(
            ndcg_at_k(ret, rel, k=k) for ret, rel in zip(all_retrieved, all_relevant)
        ) / n

    metrics["mrr"] = sum(
        reciprocal_rank(ret, rel) for ret, rel in zip(all_retrieved, all_relevant)
    ) / n

    return {k: round(v, 4) for k, v in metrics.items()}
