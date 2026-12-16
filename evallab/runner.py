"""Evaluation orchestration with isolated case failures and latency tracking."""
from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable

from evallab.metrics import aggregate, exact_match, keyword_coverage, token_f1, faithfulness_overlap
from evallab.models import EvaluationCase, EvaluationResult, RunSummary

Model = Callable[[str], str]


def evaluate(
    cases: Iterable[EvaluationCase],
    model: Model,
    *,
    model_name: str = "custom-model",
    run_id: str | None = None,
) -> RunSummary:
    """Run a callable model over cases and calculate deterministic metrics.

    Model exceptions are captured per case so one bad response does not abort a run.
    Empty datasets are valid and produce zero counts with an empty metric mapping.
    """
    results: list[EvaluationResult] = []
    for case in cases:
        started = time.perf_counter()
        try:
            response = model(case.prompt)
            if not isinstance(response, str):
                raise TypeError("model callable must return a string")
            error = None
        except Exception as exc:  # evaluation should preserve failures as data
            response, error = "", f"{type(exc).__name__}: {exc}"
        latency = (time.perf_counter() - started) * 1000
        scores: dict[str, float] = {}
        if error is None:
            if case.reference:
                scores = {
                    "exact_match": exact_match(response, case.reference),
                    "token_f1": token_f1(response, case.reference),
                    "keyword_coverage": keyword_coverage(response, case.reference),
                }
            if case.context:
                scores["faithfulness_overlap"] = faithfulness_overlap(response, case.context)
        results.append(EvaluationResult(
            case_id=case.id, prompt=case.prompt, response=response,
            reference=case.reference, scores=scores, latency_ms=latency, error=error,
        ))
    successful = sum(result.error is None for result in results)
    count = len(results)
    return RunSummary(
        run_id=run_id or str(uuid.uuid4()),
        model_name=model_name,
        total_cases=count,
        successful_cases=successful,
        failed_cases=count - successful,
        average_latency_ms=(sum(r.latency_ms for r in results) / count) if count else 0.0,
        metrics=aggregate([r.scores for r in results if r.error is None]),
        results=results,
    )
