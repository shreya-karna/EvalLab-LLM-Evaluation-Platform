"""Interfaces and parsing helpers for model-based judging."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol


class Judge(Protocol):
    def score(self, *, prompt: str, response: str, reference: str = "", context: str = "") -> float:
        """Return a normalized score in the inclusive range [0, 1]."""


@dataclass(slots=True)
class CallableJudge:
    """Adapt a user-supplied function into the Judge protocol."""

    function: object

    def score(self, *, prompt: str, response: str, reference: str = "", context: str = "") -> float:
        if not callable(self.function):
            raise TypeError("function must be callable")
        value = self.function(prompt=prompt, response=response, reference=reference, context=context)
        score = float(value)
        if not 0.0 <= score <= 1.0:
            raise ValueError("judge score must be between 0 and 1")
        return score


def parse_judge_score(payload: str) -> float:
    """Parse a JSON object containing a numeric 'score' field."""
    try:
        value = json.loads(payload)["score"]
        score = float(value)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("judge response must be JSON with a numeric 'score' field") from exc
    if not 0.0 <= score <= 1.0:
        raise ValueError("judge score must be between 0 and 1")
    return score
