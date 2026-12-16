"""Typed data structures used throughout EvalLab."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """One input and its optional expected output / context."""

    id: str
    prompt: str
    reference: str = ""
    context: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("case id must not be empty")
        if not self.prompt.strip():
            raise ValueError(f"prompt must not be empty (case {self.id})")


@dataclass(slots=True)
class EvaluationResult:
    """Model output and per-metric scores for one evaluation case."""

    case_id: str
    prompt: str
    response: str
    reference: str
    scores: dict[str, float]
    latency_ms: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RunSummary:
    """Aggregate view of a complete evaluation run."""

    run_id: str
    model_name: str
    total_cases: int
    successful_cases: int
    failed_cases: int
    average_latency_ms: float
    metrics: dict[str, float]
    results: list[EvaluationResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "total_cases": self.total_cases,
            "successful_cases": self.successful_cases,
            "failed_cases": self.failed_cases,
            "average_latency_ms": self.average_latency_ms,
            "metrics": self.metrics,
            "results": [result.to_dict() for result in self.results],
        }
