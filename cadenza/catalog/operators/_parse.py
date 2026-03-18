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


def parse_bool(val) -> bool:
    """Robustly parse a bool from LLM JSON output.

    Handles: True, False, "true", "false", "yes", "no", 1, 0, etc.
    Plain ``bool()`` is unsafe because ``bool("false") == True``.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("true", "yes", "1")
    return bool(val)
