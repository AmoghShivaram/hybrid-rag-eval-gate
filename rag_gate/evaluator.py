"""Scores for a search system, and the rule that decides pass or fail."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    text: str
    relevant: frozenset[str]  # ids of the passages that answer it


def evaluate_rag_metrics(faithfulness: float, recall: float, threshold: float = 0.75) -> dict:
    """Pass or fail for scores that were worked out elsewhere."""
    passed = faithfulness >= threshold and recall >= threshold
    return {"passed": passed, "faithfulness": faithfulness, "recall": recall, "threshold": threshold}


def evaluate(search: Callable[[str, int], list[str]], questions: list[Question], k: int = 3) -> dict[str, float]:
    """recall: share of the right passages found in the top k.
    mrr: 1 if the first result is right, 1/2 if the second is, and so on."""
    if not questions or any(not q.relevant for q in questions):
        raise ValueError("every question needs at least one relevant passage")
    recall = mrr = 0.0
    for q in questions:
        found = search(q.text, k)[:k]
        recall += len(q.relevant.intersection(found)) / len(q.relevant)
        mrr += next((1 / rank for rank, doc in enumerate(found, 1) if doc in q.relevant), 0.0)
    return {"recall": round(recall / len(questions), 4), "mrr": round(mrr / len(questions), 4)}


def gate(scores: dict[str, float], minimum: dict[str, float],
         baseline: dict[str, float] | None = None, max_drop: float = 0.02) -> list[str]:
    """Reasons to fail. An empty list means pass."""
    problems = []
    for name, floor in minimum.items():
        if name not in scores:
            problems.append(f"{name} was not measured")
        elif scores[name] < floor:
            problems.append(f"{name} is {scores[name]:.2f}, the minimum is {floor:.2f}")
    for name, old in (baseline or {}).items():
        if name in scores and old - scores[name] > max_drop + 1e-9:
            problems.append(f"{name} fell from {old:.2f} to {scores[name]:.2f}")
    return problems
