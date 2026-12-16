from evallab.models import EvaluationCase
from evallab.runner import evaluate

def test_evaluate_scores_and_summary():
    cases=[EvaluationCase("a","question","answer"),EvaluationCase("b","other","other")]
    result=evaluate(cases,lambda p:"answer" if p=="question" else "other",run_id="fixed")
    assert result.run_id=="fixed" and result.total_cases==2
    assert result.successful_cases==2 and result.failed_cases==0
    assert result.metrics["exact_match"]==1.0 and len(result.results)==2

def test_model_failure_does_not_abort_run():
    def model(prompt):
        if prompt=="bad":
            raise RuntimeError("provider unavailable")
        return "ok"
    result=evaluate([EvaluationCase("1","bad","x"),EvaluationCase("2","good","ok")],model)
    assert result.failed_cases==1 and result.successful_cases==1
    assert "provider unavailable" in result.results[0].error

def test_non_string_output_is_failure():
    result=evaluate([EvaluationCase("1","prompt")],lambda _:123)
    assert result.failed_cases==1
    assert "must return a string" in result.results[0].error

def test_empty_dataset():
    result=evaluate([],lambda p:p)
    assert result.total_cases==0 and result.average_latency_ms==0.0 and result.metrics=={}

def test_context_adds_overlap_metric():
    result=evaluate([EvaluationCase("1","q","Paris","Paris is a city")],lambda _:"Paris")
    assert result.results[0].scores["faithfulness_overlap"]==1.0
