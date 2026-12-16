# Contributing

Thanks for helping improve EvalLab.

## Local setup
1. Use Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Run `python -m pip install -e ".[dev]"`.
4. Run `pytest` and `ruff check .` before opening a pull request.

## Adding a metric
- Prefer deterministic behavior.
- Document inputs, output range, and known limitations.
- Test normal, boundary, and empty inputs.
- Never present lexical similarity as proof of factual correctness.

## Adding a model adapter
Implement a callable that accepts a prompt string and returns generated text. Keep credentials outside source control and test with mocked provider responses. Unit tests should not require network access.

## Pull requests
Explain motivation, behavior changes, tests run, and metric limitations. Keep changes focused and include representative examples.
