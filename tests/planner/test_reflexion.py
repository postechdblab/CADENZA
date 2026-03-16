"""
T-RF-*: Reflexion tests.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, call

import pytest

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.planner.logical.logical_planner import LogicalPlanner, PlanningError


def _valid_plan(table: str = "docs") -> str:
    return json.dumps({
        "version": "cadenza_plan_v1",
        "nodes": [{"id": "n0", "op": "SCAN", "table": table}],
        "output": "n0",
    })


def _bad_plan() -> str:
    """References non-existent column 'ghost' → MISSING_COLUMN."""
    return json.dumps({
        "version": "cadenza_plan_v1",
        "nodes": [
            {"id": "n0", "op": "SCAN", "table": "docs"},
            {"id": "n1", "op": "PROJECT", "input": "n0", "keep": ["ghost"]},
        ],
        "output": "n1",
    })


def _planner(lm, use_reflexion: bool, max_retries: int = 3) -> LogicalPlanner:
    return LogicalPlanner(
        catalog=CadenzaCatalog(),
        lm=lm,
        use_reflexion=use_reflexion,
        max_retries=max_retries,
    )


_SCHEMAS = {"docs": ["id", "text", "score"]}


# ── T-RF-01: reflexion=True → retry produces 2 LLM calls (reflect + correct) ──

def test_reflexion_retry_calls_lm_twice_per_retry():
    # attempt 1: bad plan → reflexion (call A: reflect, call B: correct)
    # call B returns valid plan
    lm = MagicMock()
    lm.complete.side_effect = [
        _bad_plan(),     # attempt 1: bad plan
        "I made a mistake because I used a non-existent column.",  # reflect
        _valid_plan(),   # correct
    ]
    result = _planner(lm, use_reflexion=True).plan("scan docs", _SCHEMAS)
    assert lm.complete.call_count == 3


# ── T-RF-02: reflexion=False → retry uses 1 call (no reflect turn) ───────────

def test_no_reflexion_retry_calls_lm_once_per_retry():
    lm = MagicMock()
    lm.complete.side_effect = [_bad_plan(), _valid_plan()]
    _planner(lm, use_reflexion=False).plan("scan docs", _SCHEMAS)
    assert lm.complete.call_count == 2


# ── T-RF-03: reflection turn user prompt contains ValidationError detail ──────

def test_reflection_user_prompt_contains_error_detail():
    lm = MagicMock()
    lm.complete.side_effect = [
        _bad_plan(),
        "my reflection",
        _valid_plan(),
    ]
    _planner(lm, use_reflexion=True).plan("scan docs", _SCHEMAS)

    # Second call is the reflection turn
    reflection_user = lm.complete.call_args_list[1][0][1]
    assert "ghost" in reflection_user       # error detail
    assert "MISSING_COLUMN" in reflection_user


# ── T-RF-04: correction turn user prompt contains reflection text ─────────────

def test_correction_user_prompt_contains_reflection_text():
    reflection_text = "I incorrectly referenced column ghost which does not exist."
    lm = MagicMock()
    lm.complete.side_effect = [
        _bad_plan(),
        reflection_text,
        _valid_plan(),
    ]
    _planner(lm, use_reflexion=True).plan("scan docs", _SCHEMAS)

    # Third call is the correction turn
    correction_user = lm.complete.call_args_list[2][0][1]
    assert reflection_text in correction_user


# ── T-RF-05: reflexion → valid plan returned ─────────────────────────────────

def test_reflexion_returns_valid_plan_after_correction():
    from cadenza.common.logical import Plan
    lm = MagicMock()
    lm.complete.side_effect = [_bad_plan(), "reflection", _valid_plan()]
    result = _planner(lm, use_reflexion=True).plan("scan docs", _SCHEMAS)
    assert isinstance(result, Plan)


# ── T-RF-06: reflexion + max_retries exhausted → PlanningError ───────────────

def test_reflexion_raises_planning_error_when_exhausted():
    # max_retries=2: attempt 1 fails → reflect + correct (both fail) → raise
    lm = MagicMock()
    lm.complete.side_effect = [
        _bad_plan(),   # attempt 1
        "reflection",  # reflect
        _bad_plan(),   # correct (still bad) → attempt 2 exhausted
    ]
    with pytest.raises(PlanningError):
        _planner(lm, use_reflexion=True, max_retries=2).plan("scan docs", _SCHEMAS)


def test_reflexion_total_call_count_bounded_by_max_retries():
    # max_retries=3: each retry = bad + reflect + correct
    # attempt 1: bad → no reflexion yet (first failure triggers reflect next)
    # After max_retries=3 planning attempts, should stop
    lm = MagicMock()
    lm.complete.side_effect = [_bad_plan()] * 10 + ["reflection"] * 10
    with pytest.raises(PlanningError):
        _planner(lm, use_reflexion=True, max_retries=3).plan("scan docs", _SCHEMAS)
    # Should not exceed 3 planning attempts worth of calls
    assert lm.complete.call_count <= 7  # 3 attempts * (1 plan + 1 reflect + 1 correct) - last reflect/correct
