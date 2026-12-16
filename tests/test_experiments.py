import pytest

from evallab.experiments import compare_runs
from evallab.models import RunSummary


def summary(metrics, latency=100.0):
    return RunSummary(
        run_id="run",
        model_name="test",
        total_cases=2,
        successful_cases=2,
        failed_cases=0,
        average_latency_ms=latency,
        metrics=metrics,
        results=[],
    )


def test_compare_runs_detects_score_drop_and_latency_regression():
    baseline = summary({"faithfulness": 0.95, "relevance": 0.90}, 100)
    current = summary({"faithfulness": 0.90, "relevance": 0.91}, 125)
    regressions = compare_runs(baseline, current)
    assert [item.metric for item in regressions] == ["faithfulness", "average_latency_ms"]
    assert regressions[0].delta == pytest.approx(-0.05)
    assert regressions[1].delta == pytest.approx(25)


def test_compare_runs_ignores_small_drops_and_missing_metrics():
    baseline = summary({"accuracy": 0.9, "old_metric": 1.0})
    current = summary({"accuracy": 0.89, "new_metric": 0.0})
    assert compare_runs(baseline, current) == []


def test_compare_runs_thresholds_are_configurable():
    baseline = summary({"accuracy": 0.9})
    current = summary({"accuracy": 0.85})
    assert compare_runs(baseline, current, score_drop_threshold=0.10) == []
    assert len(compare_runs(baseline, current, score_drop_threshold=0.01)) == 1


def test_compare_runs_rejects_negative_thresholds():
    with pytest.raises(ValueError):
        compare_runs(summary({}), summary({}), score_drop_threshold=-0.1)
