"""
planner/logical/parser.py
──────────────────────────────
PlanParser — converts raw LLM output (string) into a Plan object.

Handles:
  - Bare JSON objects
  - JSON wrapped in markdown code fences (```json ... ``` or ``` ... ```)
  - Pydantic validation errors → ParseError with clear message

Exported:
    ParseError
    PlanParser
"""
from __future__ import annotations

import json
import re
from typing import Any

from cadenza.common.logical import Plan


# ── ParseError ────────────────────────────────────────────────────────────────

class ParseError(Exception):
    """Raised when LLM output cannot be parsed into a Plan."""
    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


# ── Code-fence stripper ───────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _strip_fence(text: str) -> str:
    """Extract content from a markdown code fence, or return text unchanged."""
    m = _FENCE_RE.search(text)
    return m.group(1).strip() if m else text.strip()


def _extract_json_object(text: str) -> str:
    """Find the first {...} block in text (handles leading/trailing prose)."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ParseError("No JSON object found in LLM output.", raw=text)
    return text[start:end + 1]


# ── PlanParser ────────────────────────────────────────────────────────────────

class PlanParser:
    """Parses a raw LLM response string into a Plan.

    Usage:
        parser = PlanParser()
        plan = parser.parse(llm_output)
    """

    def parse(self, raw: str) -> tuple[Plan, str]:
        """Parse raw LLM output → (Plan, reasoning).

        Supports two formats:
          - Wrapper: {"reasoning": "...", "plan": {...}}
          - Bare plan: {"version": "cadenza_plan_v1", "nodes": [...], ...}

        Returns (plan, reasoning) where reasoning is "" for bare plans.
        Raises ParseError if the string cannot be converted to a valid Plan.
        """
        cleaned = _strip_fence(raw)
        cleaned = _extract_json_object(cleaned)

        try:
            data: Any = json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ParseError(f"Invalid JSON: {e}", raw=raw) from e

        if not isinstance(data, dict):
            raise ParseError(
                f"Expected a JSON object, got {type(data).__name__}.", raw=raw
            )

        # Wrapper format: {"reasoning": "...", "plan": {...}}
        reasoning = ""
        if "reasoning" in data and "plan" in data:
            reasoning = str(data.get("reasoning", ""))
            data = data["plan"]

        try:
            return Plan.model_validate(data), reasoning
        except Exception as e:
            raise ParseError(f"Plan schema validation failed: {e}", raw=raw) from e
