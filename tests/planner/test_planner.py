"""
T-LP-*: LogicalPlanner control-flow tests (mock LM).
T-BH-*: Behavioral tests (real LM, marked slow — skipped by default).
"""
from __future__ import annotations

import json
from typing import List
from unittest.mock import MagicMock

import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec
from cadenza.common.logical import Plan
from cadenza.execution.plan_validator import ValidationError
from cadenza.planner.logical.logical_planner import LMAdapter, LogicalPlanner, PlanningError


# ── Helpers ───────────────────────────────────────────────────────────────────

def _minimal_plan(table: str = "docs") -> str:
    return json.dumps({
        "reasoning": "Scan all rows as baseline.",
        "plan": {
            "version": "cadenza_plan_v1",
            "nodes": [{"id": "n0", "op": "SCAN", "table": table}],
            "output": "n0",
        },
    })


def _filter_plan() -> str:
    return json.dumps({
        "reasoning": "Filter rows by score threshold.",
        "plan": {
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "FILTER", "input": "n0",
                 "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
            ],
            "output": "n1",
        },
    })


def _bad_project_plan() -> str:
    """Plan referencing a column that doesn't exist → MISSING_COLUMN."""
    return json.dumps({
        "version": "cadenza_plan_v1",
        "nodes": [
            {"id": "n0", "op": "SCAN", "table": "docs"},
            {"id": "n1", "op": "PROJECT", "input": "n0", "keep": ["ghost"]},
        ],
        "output": "n1",
    })


def _mock_lm(*responses: str) -> MagicMock:
    """LM mock that returns responses in order."""
    lm = MagicMock()
    lm.complete.side_effect = list(responses)
    return lm


def _planner(lm, catalog=None, b_log=1, b_ref=2, use_reflexion=False) -> LogicalPlanner:
    return LogicalPlanner(
        catalog=catalog or CadenzaCatalog(),
        lm=lm,
        b_log=b_log,
        b_ref=b_ref,
        use_reflexion=use_reflexion,
    )


_SCHEMAS = {"docs": ["id", "text", "score"]}


# ── T-LP-01: valid plan on first try ─────────────────────────────────────────

def test_returns_plan_on_first_try():
    lm = _mock_lm(_minimal_plan())
    result = _planner(lm).plan("scan docs", _SCHEMAS)
    assert isinstance(result, Plan)
    assert lm.complete.call_count == 1


# ── T-LP-02: invalid JSON first, valid second → retries once ─────────────────

def test_retries_on_invalid_json():
    lm = _mock_lm("not json at all", _minimal_plan())
    result = _planner(lm).plan("scan docs", _SCHEMAS)
    assert isinstance(result, Plan)
    assert lm.complete.call_count == 2


# ── T-LP-03: MISSING_COLUMN on first try, fixed on second ────────────────────

def test_retries_on_validation_error():
    lm = _mock_lm(_bad_project_plan(), _minimal_plan())
    result = _planner(lm).plan("scan docs", _SCHEMAS)
    assert isinstance(result, Plan)
    assert lm.complete.call_count == 2


def test_retry_prompt_contains_error_detail():
    """Error detail from ValidationError must appear in the retry user prompt."""
    lm = _mock_lm(_bad_project_plan(), _minimal_plan())
    _planner(lm).plan("scan docs", _SCHEMAS)
    # second call's user prompt should mention the missing column
    second_user_prompt = lm.complete.call_args_list[1][0][1]  # positional arg 1
    assert "ghost" in second_user_prompt


# ── T-LP-04: consistently invalid → PlanningError ────────────────────────────

def test_raises_planning_error_after_all_rounds():
    # max_attempts = b_log(1) + 3 dedup retries = 4, each up to (1+b_ref)=3 calls = 12
    lm = _mock_lm(*["not json"] * 12)
    with pytest.raises(PlanningError):
        _planner(lm, b_log=1, b_ref=2).plan("scan docs", _SCHEMAS)


def test_planning_error_b_ref_respected():
    lm = _mock_lm(*["not json"] * 8)
    with pytest.raises(PlanningError):
        _planner(lm, b_log=1, b_ref=1).plan("scan docs", _SCHEMAS)


# ── T-LP-05: PlanningError carries last_errors and last_raw ──────────────────

def test_planning_error_last_errors_populated():
    lm = _mock_lm(*[_bad_project_plan()] * 12)
    with pytest.raises(PlanningError) as exc:
        _planner(lm, b_log=1, b_ref=2).plan("scan docs", _SCHEMAS)
    assert len(exc.value.last_errors) > 0


def test_planning_error_last_raw_populated():
    lm = _mock_lm(*["not json at all"] * 8)
    with pytest.raises(PlanningError) as exc:
        _planner(lm, b_log=1, b_ref=1).plan("scan docs", _SCHEMAS)
    assert "not json" in exc.value.last_raw


# ── T-LP-06: returned Plan passes PlanValidator ───────────────────────────────

def test_returned_plan_is_valid():
    from cadenza.execution.plan_validator import PlanValidator
    lm = _mock_lm(_filter_plan())
    cat = CadenzaCatalog()
    result = _planner(lm, catalog=cat).plan("filter by score", _SCHEMAS)
    errors = PlanValidator(cat).validate(result, _SCHEMAS)
    assert errors == []


# ── LMAdapter Protocol check ──────────────────────────────────────────────────

def test_lm_adapter_protocol_satisfied_by_mock():
    lm = _mock_lm(_minimal_plan())
    assert isinstance(lm, LMAdapter)


# ── T-BH-*: Behavioral tests (real LM) ───────────────────────────────────────

pytestmark_slow = pytest.mark.slow


@pytest.mark.slow
def test_bh_tier1_filter_intent(real_lm, real_catalog):
    """Tier 1: filter intent → plan contains FILTER node."""
    planner = LogicalPlanner(catalog=real_catalog, lm=real_lm)
    plan = planner.plan(
        "Find all documents with score greater than 0.8",
        {"docs": ["id", "text", "score"]},
    )
    ops = {n.op for n in plan.nodes}
    assert "FILTER" in ops


@pytest.mark.slow
def test_bh_tier1_topk_intent(real_lm, real_catalog):
    """Tier 1: top-k intent → plan contains TOPK node."""
    planner = LogicalPlanner(catalog=real_catalog, lm=real_lm)
    plan = planner.plan(
        "Return the top 5 documents ranked by score",
        {"docs": ["id", "text", "score"]},
    )
    ops = {n.op for n in plan.nodes}
    assert "TOPK" in ops or "SORT" in ops


@pytest.mark.slow
def test_bh_tier1_aggregate_intent(real_lm, real_catalog):
    """Tier 1: aggregate intent → plan contains REDUCE node."""
    planner = LogicalPlanner(catalog=real_catalog, lm=real_lm)
    plan = planner.plan(
        "Count how many documents there are per category",
        {"docs": ["id", "text", "category"]},
    )
    ops = {n.op for n in plan.nodes}
    assert "REDUCE" in ops


@pytest.mark.slow
def test_bh_no_hallucinated_columns(real_lm, real_catalog):
    """Columns referenced in plan must exist in the provided schema."""
    from cadenza.execution.plan_validator import PlanValidator
    planner = LogicalPlanner(catalog=real_catalog, lm=real_lm)
    schemas = {"docs": ["id", "text", "score"]}
    plan = planner.plan("Filter relevant docs and return id and score", schemas)
    errors = PlanValidator(real_catalog).validate(plan, schemas)
    column_errors = [e for e in errors if e.error_code == "MISSING_COLUMN"]
    assert column_errors == [], f"Hallucinated columns: {column_errors}"


@pytest.mark.slow
def test_bh_tier2_enrich_then_filter(real_lm, catalog_with_cls):
    """Tier 2: classify then filter → CATALOG node appears before FILTER."""
    planner = LogicalPlanner(catalog=catalog_with_cls, lm=real_lm)
    plan = planner.plan(
        "Classify documents by sentiment and keep only the positive ones",
        {"docs": ["id", "text"]},
    )
    ops = [n.op for n in plan.nodes]
    assert "CATALOG" in ops
    assert "FILTER" in ops
    assert ops.index("CATALOG") < ops.index("FILTER")


# ── Reflexion tests ──────────────────────────────────────────────────────────

def test_reflexion_calls_lm_for_reflection():
    """With reflexion on, validation error triggers an extra LM call for reflection."""
    # round 0 (draft): bad plan → reflect → round 1 (refine): good plan
    lm = _mock_lm(_bad_project_plan(), "reflection text", _minimal_plan())
    result = _planner(lm, b_log=1, b_ref=2, use_reflexion=True).plan("scan docs", _SCHEMAS)
    assert isinstance(result, Plan)
    # 3 calls: draft + reflexion + refine
    assert lm.complete.call_count == 3


def test_reflexion_includes_plan_structure_in_prompt():
    """Reflection prompt should contain the failed plan's node structure."""
    lm = _mock_lm(_bad_project_plan(), "reflection text", _minimal_plan())
    _planner(lm, b_log=1, b_ref=2, use_reflexion=True).plan("scan docs", _SCHEMAS)
    # The reflexion call is the 2nd LM call
    reflection_prompt = lm.complete.call_args_list[1][0][1]  # positional arg 1 (user)
    assert "plan structure" in reflection_prompt.lower() or '"op"' in reflection_prompt


def test_reflexion_analysis_injected_into_retry_prompt():
    """The LLM's reflection text is injected into the next retry prompt."""
    lm = _mock_lm(_bad_project_plan(), "I made an error with column ghost", _minimal_plan())
    _planner(lm, b_log=1, b_ref=2, use_reflexion=True).plan("scan docs", _SCHEMAS)
    # The 3rd call is the retry with the reflection injected
    retry_prompt = lm.complete.call_args_list[2][0][1]
    assert "I made an error with column ghost" in retry_prompt


def test_reflexion_default_is_true():
    """LogicalPlanner defaults to use_reflexion=True."""
    planner = LogicalPlanner(catalog=CadenzaCatalog(), lm=_mock_lm())
    assert planner._use_reflexion is True


# ── T-LP-07: plan_candidates passes prior plans for diversity ────────────────

def test_plan_candidates_passes_prior_reasonings_to_second_seed():
    """With b_log=2, after first plan succeeds, second prompt has prior reasoning."""
    # Give enough responses for max_attempts = b_log(2) + 3 = 5
    lm = _mock_lm(
        _minimal_plan(),       # seed 0: accepted (sig=())
        _filter_plan(),        # seed 1: deduped (sig=() same)
        _filter_plan(),        # retry: deduped again
        _filter_plan(),        # retry: deduped again
        _filter_plan(),        # retry: deduped, give up
    )
    planner = _planner(lm, b_log=2, b_ref=0)
    planner.plan_candidates("scan docs", _SCHEMAS)
    # Second+ calls should have prior reasoning or rejection note
    assert lm.complete.call_count >= 2
    second_user_prompt = lm.complete.call_args_list[1][0][1]
    assert "Previous approaches" in second_user_prompt


def test_plan_candidates_first_seed_has_no_prior_reasonings():
    """The first seed attempt should NOT contain the diversity section."""
    lm = _mock_lm(_minimal_plan(), *[_filter_plan()] * 5)
    planner = _planner(lm, b_log=2, b_ref=0)
    planner.plan_candidates("scan docs", _SCHEMAS)
    first_user_prompt = lm.complete.call_args_list[0][0][1]
    assert "Previous reasoning" not in first_user_prompt
