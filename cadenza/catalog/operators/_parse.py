"""Shared utilities for parsing LLM responses in operator post-processors."""
from __future__ import annotations

import json
import re

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_JSON_ARR_RE = re.compile(r"\[.*\]", re.DOTALL)
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def parse_json_object(text: str) -> dict:
    """Extract and parse the first JSON object from a string.

    Returns an empty dict on failure.
    """
    try:
        m = _JSON_OBJ_RE.search(str(text))
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def parse_json_array(text: str) -> list:
    """Extract and parse the first JSON array from a string.

    Returns an empty list on failure.
    """
    try:
        m = _JSON_ARR_RE.search(str(text))
        return json.loads(m.group(0)) if m else []
    except Exception:
        return []


def parse_first_number(text: str, default: float = 0.5) -> float:
    """Extract the first number from a string.

    Returns *default* if no number is found.
    """
    nums = _NUM_RE.findall(str(text))
    return float(nums[0]) if nums else default
