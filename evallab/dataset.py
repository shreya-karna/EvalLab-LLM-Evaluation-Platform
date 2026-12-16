"""JSONL dataset loading and saving."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from evallab.models import EvaluationCase


def load_jsonl(path: str | Path) -> list[EvaluationCase]:
    """Load cases from JSON Lines, reporting the offending line on errors."""
    cases: list[EvaluationCase] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                item = json.loads(line)
                cases.append(EvaluationCase(**item))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid dataset row at line {line_number}: {exc}") from exc
    return cases


def save_jsonl(cases: Iterable[EvaluationCase], path: str | Path) -> None:
    """Write cases as UTF-8 JSONL."""
    with Path(path).open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(json.dumps({
                "id": case.id, "prompt": case.prompt, "reference": case.reference,
                "context": case.context, "metadata": case.metadata,
            }, ensure_ascii=False) + "\n")
