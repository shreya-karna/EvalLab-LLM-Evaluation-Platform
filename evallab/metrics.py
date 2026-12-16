"""Dependency-free, deterministic evaluation metrics."""
from __future__ import annotations

import re
from collections import Counter
from typing import Callable

Metric = Callable[[str, str], float]


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def exact_match(prediction: str, reference: str) -> float:
    """Return 1 for normalized exact equality, otherwise 0."""
    return float(_normalize(prediction) == _normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """Multiset token F1; robust to word order while respecting repetitions."""
    pred = _normalize(prediction).split()
    ref = _normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def keyword_coverage(prediction: str, reference: str) -> float:
    """Fraction of unique reference tokens present in the prediction."""
    expected = set(_normalize(reference).split())
    if not expected:
        return 1.0
    actual = set(_normalize(prediction).split())
    return len(expected & actual) / len(expected)


def faithfulness_overlap(response: str, context: str) -> float:
    """A transparent lexical support heuristic, not a semantic truth detector.

    Scores the fraction of unique response tokens also found in the supplied
    context. Use a trained judge or human review for production factuality claims.
    """
    claims = set(_normalize(response).split())
    evidence = set(_normalize(context).split())
    if not claims:
        return 1.0
    if not evidence:
        return 0.0
    return len(claims & evidence) / len(claims)


def aggregate(scores: list[dict[str, float]]) -> dict[str, float]:
    """Average each metric over cases that produced that metric."""
    names = sorted({name for item in scores for name in item})
    return {
        name: sum(item[name] for item in scores if name in item)
        / sum(name in item for item in scores)
        for name in names
    }
