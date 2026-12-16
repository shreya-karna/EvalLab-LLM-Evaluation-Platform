"""EvalLab: reproducible evaluation for LLM applications."""

from evallab.dataset import load_jsonl, save_jsonl
from evallab.metrics import exact_match, token_f1, keyword_coverage
from evallab.models import EvaluationCase, EvaluationResult, RunSummary
from evallab.runner import evaluate
from evallab.experiments import Regression, compare_runs

__all__ = [
    "EvaluationCase", "EvaluationResult", "RunSummary", "evaluate",
    "load_jsonl", "save_jsonl", "exact_match", "token_f1", "keyword_coverage",
    "Regression", "compare_runs",
]
__version__ = "0.1.0"
