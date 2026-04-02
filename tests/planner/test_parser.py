"""
T-PP-*: PlanParser tests.
"""
from __future__ import annotations

import json
import pytest

from cadenza.common.logical import Plan
from cadenza.planner.logical.parser import ParseError, PlanParser


@pytest.fixture
def parser() -> PlanParser:
    return PlanParser()


def _minimal_plan_json(**overrides) -> str:
    data = {
        "version": "cadenza_plan_v1",
        "nodes": [{"id": "n0", "op": "SCAN", "table": "docs"}],
        "output": "n0",
    }
    data.update(overrides)
    return json.dumps(data)


# ── T-PP-01: valid JSON → Plan ────────────────────────────────────────────────

def test_parse_valid_json(parser):
    plan, _ = parser.parse(_minimal_plan_json())
    assert isinstance(plan, Plan)
    assert len(plan.nodes) == 1
    assert plan.output == "n0"


# ── T-PP-02: markdown code fence stripped ─────────────────────────────────────

def test_parse_json_in_code_fence(parser):
    raw = f"```json\n{_minimal_plan_json()}\n```"
    plan, _ = parser.parse(raw)
    assert isinstance(plan, Plan)


def test_parse_json_in_plain_fence(parser):
    raw = f"```\n{_minimal_plan_json()}\n```"
    plan, _ = parser.parse(raw)
    assert isinstance(plan, Plan)


def test_parse_json_with_leading_prose(parser):
    raw = f"Here is the plan:\n{_minimal_plan_json()}\nDone."
    plan, _ = parser.parse(raw)
    assert isinstance(plan, Plan)


# ── T-PP-03: malformed JSON → ParseError ─────────────────────────────────────

def test_parse_malformed_json_raises(parser):
    with pytest.raises(ParseError) as exc:
        parser.parse("{ not valid json }")
    assert "Invalid JSON" in str(exc.value)


def test_parse_no_json_object_raises(parser):
    with pytest.raises(ParseError) as exc:
        parser.parse("I cannot produce a plan for this intent.")
    assert "No JSON object" in str(exc.value)


def test_parse_error_preserves_raw(parser):
    raw = "definitely not json"
    with pytest.raises(ParseError) as exc:
        parser.parse(raw)
    assert exc.value.raw == raw


# ── T-PP-04: wrong Pydantic schema → ParseError ───────────────────────────────

def test_parse_missing_output_field_raises(parser):
    data = {"version": "cadenza_plan_v1", "nodes": []}
    with pytest.raises(ParseError) as exc:
        parser.parse(json.dumps(data))
    assert "validation failed" in str(exc.value).lower()


def test_parse_unknown_op_raises(parser):
    data = {
        "version": "cadenza_plan_v1",
        "nodes": [{"id": "n0", "op": "UNKNOWN_OP", "table": "docs"}],
        "output": "n0",
    }
    with pytest.raises(ParseError):
        parser.parse(json.dumps(data))
