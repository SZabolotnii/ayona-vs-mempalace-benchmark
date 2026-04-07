"""
Retrieval metrics: R@k, MRR, NDCG@k, bootstrap confidence intervals.
"""
import math
import random
from typing import List


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Binary recall: is any relevant item in top-k retrieved?"""
    return 1.0 if set(retrieved[:k]) & set(relevant) else 0.0


def mrr(retrieved: List[str], relevant: List[str]) -> float:
    """Mean Reciprocal Rank: 1/(rank of first relevant item)."""
    relevant_set = set(relevant)
    for i, item in enumerate(retrieved):
        if item in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def dcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    relevant_set = set(relevant)
    return sum(
        1.0 / math.log2(i + 2)
        for i, item in enumerate(retrieved[:k])
        if item in relevant_set
    )


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    dcg = dcg_at_k(retrieved, relevant, k)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def aggregate_metrics(results: list, k_values: list = None) -> dict:
    """Compute aggregate metrics over a list of per-question results.

    Each result dict must have 'retrieved_ids' and 'relevant_ids'.
    """
    if k_values is None:
        k_values = [1, 5, 10]
    n = len(results)
    if n == 0:
        return {}

    metrics = {}
    for k in k_values:
        recalls = [recall_at_k(r["retrieved_ids"], r["relevant_ids"], k) for r in results]
        metrics[f"R@{k}"] = sum(recalls) / n

    mrr_scores = [mrr(r["retrieved_ids"], r["relevant_ids"]) for r in results]
    metrics["MRR"] = sum(mrr_scores) / n

    ndcg_scores = [ndcg_at_k(r["retrieved_ids"], r["relevant_ids"], 10) for r in results]
    metrics["NDCG@10"] = sum(ndcg_scores) / n
    return metrics


def aggregate_by_category(results: list, k_values: list = None) -> dict:
    categories = {}
    for r in results:
        cat = r.get("question_type", "unknown")
        categories.setdefault(cat, []).append(r)
    return {cat: aggregate_metrics(items, k_values) for cat, items in sorted(categories.items())}


def bootstrap_ci(
    results: list,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple:
    rng = random.Random(seed)
    n = len(results)
    scores = sorted(metric_fn(rng.choices(results, k=n)) for _ in range(n_bootstrap))
    alpha = (1 - confidence) / 2
    return scores[int(alpha * n_bootstrap)], scores[int((1 - alpha) * n_bootstrap)]
