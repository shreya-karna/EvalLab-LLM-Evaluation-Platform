# EvalLab — LLM Evaluation & Experimentation Framework

[![Tests](https://github.com/shreya-karna/EvalLab-LLM-Evaluation-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/shreya-karna/EvalLab-LLM-Evaluation-Platform/actions/workflows/ci.yml)

EvalLab is a lightweight, reproducible toolkit for evaluating LLM applications. It runs model adapters against JSONL datasets, calculates transparent metrics, captures failures per example, and exports machine-readable reports.

## Features
- JSONL evaluation datasets and typed case/result models
- Deterministic exact match, token F1, and keyword coverage metrics
- Context overlap heuristic with documented limitations
- Callable model adapter, latency tracking, and per-case error isolation
- LLM-as-a-judge protocol and strict normalized-score validation
- Baseline comparison with score-drop and latency regression detection
- Optional Streamlit dashboard for exported evaluation reports
- CLI, optional FastAPI endpoint, example dataset, pytest suite, and CI

## Quick start
Requires Python 3.10+.

```bash
git clone https://github.com/shreya-karna/EvalLab-LLM-Evaluation-Platform.git
cd EvalLab-LLM-Evaluation-Platform
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

Run the deterministic demo:

```bash
evallab examples/sample.jsonl --output eval-results.json
```

The demo adapter echoes the prompt, so no API key is needed. Replace it with a callable that accepts a prompt and returns model text to evaluate a real provider. The core package has no mandatory third-party runtime dependencies.

## Python usage

```python
from evallab import EvaluationCase, evaluate

cases = [EvaluationCase(
    id="capital-of-france",
    prompt="What is the capital of France?",
    reference="Paris",
    context="Paris is the capital of France.",
)]

def my_model(prompt: str) -> str:
    # Call your provider here; load credentials from environment variables.
    return "Paris"

summary = evaluate(cases, my_model, model_name="my-model-v1")
print(summary.to_dict())
```

## Optional HTTP API

```bash
python -m pip install -e ".[api]"
uvicorn evallab.api:app --reload
```

- `GET /health` — health check
- `POST /evaluate` — evaluate up to 500 supplied cases using the echo demo adapter

Example request body:

```json
{"model_name":"demo","cases":[{"id":"case-1","prompt":"What is 2 + 2?","reference":"4"}]}
```

The optional dashboard can be launched with `python -m pip install -e ".[dashboard]"` followed by `streamlit run dashboard.py`. Upload a report produced by the CLI to inspect aggregate scores and case-level failures.

The API is a local demonstration, not production-hardened. Add authentication, rate limiting, persistence, and a real provider adapter before deployment.

## Metrics and caveats

| Metric | What it measures | Limitation |
|---|---|---|
| Exact match | Normalized string equality | Strict for open-ended answers |
| Token F1 | Token overlap precision/recall | Does not understand semantic equivalence |
| Keyword coverage | Unique reference-token coverage | Can reward keyword stuffing |
| Faithfulness overlap | Response-token overlap with context | Lexical heuristic, **not** factuality or entailment |

Scores are diagnostics, not universal quality measures. Use task-specific datasets, human review, and calibrated semantic judges for open-ended or high-stakes applications.

## Layout

```text
evallab/       Core package, metrics, runner, CLI, optional API
examples/      Sample JSONL evaluation dataset
tests/         Unit tests for metrics, data, judges, and runner
.github/       Continuous integration workflow
```

## Roadmap
- [x] Core evaluation engine and deterministic metrics
- [x] JSONL datasets, CLI, API, and tests
- [x] Judge protocol and CI
- [ ] Provider adapters (hosted and local models)
- [ ] Pairwise comparisons and confidence intervals
- [x] JSON report dashboard and run regression comparison
- [ ] Persistent experiment history
- [ ] Human annotation and judge calibration

## Development
```bash
python -m pip install -e ".[dev]"
pytest
ruff check --select E4,E7,E9,F .
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under MIT; see [LICENSE](LICENSE).
