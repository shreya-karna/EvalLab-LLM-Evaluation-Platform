"""Command-line interface for running local or hosted-model evaluations."""
import argparse
import json
from pathlib import Path

from evallab.dataset import load_jsonl
from evallab.providers import OpenAICompatibleChat
from evallab.runner import evaluate


def echo_model(prompt: str) -> str:
    """Deterministic demo adapter; replace with a real model provider."""
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an EvalLab dataset.")
    parser.add_argument("dataset", nargs="?", default="examples/sample.jsonl")
    parser.add_argument("--output", default="eval-results.json")
    parser.add_argument("--provider", choices=("echo", "openai-compatible"), default="echo")
    parser.add_argument("--model-name", default="echo-demo")
    parser.add_argument("--base-url", default="https://api.openai.com/v1")
    args = parser.parse_args()

    model = echo_model
    if args.provider == "openai-compatible":
        model = OpenAICompatibleChat(args.model_name, base_url=args.base_url)

    summary = evaluate(load_jsonl(args.dataset), model, model_name=args.model_name)
    Path(args.output).write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": summary.run_id,
        "total_cases": summary.total_cases,
        "successful_cases": summary.successful_cases,
        "failed_cases": summary.failed_cases,
        "metrics": summary.metrics,
        "output": args.output,
    }, indent=2))


if __name__ == "__main__":
    main()
