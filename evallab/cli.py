import argparse
import json
from pathlib import Path
from evallab.dataset import load_jsonl
from evallab.runner import evaluate

def echo_model(prompt: str) -> str:
    """Deterministic demo adapter; replace with a real model provider."""
    return prompt

def main() -> None:
    parser=argparse.ArgumentParser(description="Run an EvalLab dataset.")
    parser.add_argument("dataset",nargs="?",default="examples/sample.jsonl")
    parser.add_argument("--output",default="eval-results.json")
    parser.add_argument("--model-name",default="echo-demo")
    args=parser.parse_args()
    summary=evaluate(load_jsonl(args.dataset),echo_model,model_name=args.model_name)
    Path(args.output).write_text(json.dumps(summary.to_dict(),indent=2),encoding="utf-8")
    print(json.dumps({"run_id":summary.run_id,"total_cases":summary.total_cases,
      "successful_cases":summary.successful_cases,"failed_cases":summary.failed_cases,
      "metrics":summary.metrics,"output":args.output},indent=2))

if __name__=="__main__":
    main()
