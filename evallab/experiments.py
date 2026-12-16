"""Utilities for comparing evaluation runs and detecting score regressions."""
from __future__ import annotations

from dataclasses import dataclass

from evallab.models import RunSummary


@dataclass(frozen=True, slots=True)
class Regression:
    """A metric whose value moved in an undesirable direction."""

    metric: str
    baseline: float
    current: float
    delta: float


def compare_runs(
    baseline: RunSummary,
    current: RunSummary,
    *,
    score_drop_threshold: float = 0.02,
    latency_increase_threshold: float = 0.20,
) -> list[Regression]:
    """Find meaningful score drops and relative latency increases.

    Score thresholds are absolute score points (for example, 0.02 means two
    percentage points). Latency threshold is relative (0.20 means 20% slower).
    Metrics absent from either run are skipped rather than guessed.
    """
    if score_drop_threshold < 0 or latency_increase_threshold < 0:
        raise ValueError("regression thresholds must be non-negative")

    regressions: list[Regression] = []
    for metric in sorted(set(baseline.metrics) & set(current.metrics)):
        before, after = baseline.metrics[metric], current.metrics[metric]
        delta = after - before
        if delta <= -score_drop_threshold:
            regressions.append(Regression(metric, before, after, delta))

    before_latency = baseline.average_latency_ms
    after_latency = current.average_latency_ms
    if before_latency > 0 and after_latency > before_latency * (1 + latency_increase_threshold):
        regressions.append(Regression(
            "average_latency_ms",
            before_latency,
            after_latency,
            after_latency - before_latency,
        ))
    return regressions
