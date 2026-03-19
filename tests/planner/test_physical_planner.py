"""
T-PP-* — PhysicalPlanner end-to-end tests.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.catalog.physical_operator import AlwaysStage, FnBackend, PhysicalOperator
from cadenza.common.logical import CatalogNode, Plan, ScanNode, TuneSpec
from cadenza.common.physical import PhysicalPlan
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.physical_planner import PhysicalPlanner


# ── Helpers ───────────────────────────────────────────────────────────────────

def _identity_fn(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(out="x")


def _make_catalog() -> CadenzaCatalog:
    op = PhysicalOperator(stages=[
        AlwaysStage(role="general_purpose", backend=FnBackend(fn=_identity_fn)),
    ])
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpA",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="test op",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    cat.register_physical(PhysicalImplSpec(
        impl_id="OpA_impl",
        logical_name="OpA",
        backend="cascade",
        operator=op,
    ))
    return cat


def _make_candidate(output: str = "n1") -> Plan:
    return Plan(nodes=[
        ScanNode(id="n0", table="docs"),
        CatalogNode(id=output, name="OpA", input="n0", output_prefix="op_"),
    ], output=output)


def _make_planner(catalog: CadenzaCatalog) -> PhysicalPlanner:
    config = PhysicalConfig(
        bo_n_trials=2,
        router_strategy="random",
    )
    mock_rm = MagicMock(name="ResourceManager")
    return PhysicalPlanner(catalog=catalog, config=config, rm=mock_rm)


def _make_physical_plan(score_to_return: float) -> PhysicalPlan:
    """Stub PhysicalPlan annotated with a score for use in mock results."""
    plan = _make_candidate()
    return PhysicalPlan(plan=plan)


# ── T-PP-01 ───────────────────────────────────────────────────────────────────

def test_pp_01_single_candidate_returns_physical_plan():
    """Single candidate → compile + optimize → PhysicalPlan returned."""
    catalog = _make_catalog()
    planner = _make_planner(catalog)
    candidate = _make_candidate()

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [0, 1]})

    # Mock optimizer.optimize to avoid real BO
    stub_pp = PhysicalPlan(plan=candidate)
    planner.optimizer.optimize = MagicMock(return_value={"plan": stub_pp, "score": 0.5})

    result = planner.plan([candidate], val_df, gt_df)

    assert isinstance(result, PhysicalPlan)
    planner.optimizer.optimize.assert_called_once()


def test_pp_01_empty_candidates_raises():
    """No candidates → ValueError."""
    catalog = _make_catalog()
    planner = _make_planner(catalog)
    with pytest.raises(ValueError, match="candidates must be non-empty"):
        planner.plan([], pd.DataFrame(), pd.DataFrame())


# ── T-PP-02 ───────────────────────────────────────────────────────────────────

def test_pp_02_multiple_candidates_returns_highest_score():
    """Two candidates with different scores → plan with higher score selected."""
    catalog = _make_catalog()
    planner = _make_planner(catalog)

    c1 = _make_candidate("n1")
    c2 = _make_candidate("n2")

    pp_low = PhysicalPlan(plan=c1)
    pp_high = PhysicalPlan(plan=c2)

    optimize_results = [
        {"plan": pp_low, "score": 0.2},
        {"plan": pp_high, "score": 0.9},
    ]
    planner.optimizer.optimize = MagicMock(side_effect=optimize_results)

    val_df = pd.DataFrame({"text": ["a"]})
    gt_df = pd.DataFrame({"label": [1]})

    result = planner.plan([c1, c2], val_df, gt_df)

    assert result is pp_high, "Should return the plan with the higher score"
    assert planner.optimizer.optimize.call_count == 2


def test_pp_02_score_tiebreak_returns_first_encountered():
    """When scores are equal, the first plan with that score is returned."""
    catalog = _make_catalog()
    planner = _make_planner(catalog)

    c1 = _make_candidate("n1")
    c2 = _make_candidate("n2")
    pp1 = PhysicalPlan(plan=c1)
    pp2 = PhysicalPlan(plan=c2)

    planner.optimizer.optimize = MagicMock(side_effect=[
        {"plan": pp1, "score": 0.7},
        {"plan": pp2, "score": 0.7},
    ])

    val_df = pd.DataFrame({"text": ["a"]})
    gt_df = pd.DataFrame({"label": [1]})
    result = planner.plan([c1, c2], val_df, gt_df)

    # First plan with that score wins (score > best_score is strict)
    assert result is pp1


def test_pp_02_compiler_called_before_optimizer():
    """compile_plans is always called before optimizer.optimize."""
    catalog = _make_catalog()
    planner = _make_planner(catalog)
    candidate = _make_candidate()

    stub_pp = PhysicalPlan(plan=candidate)
    call_order: list[str] = []

    original_compile = planner.compiler.compile_plans
    def tracking_compile(plans):
        call_order.append("compile")
        return original_compile(plans)
    planner.compiler.compile_plans = tracking_compile

    def tracking_optimize(*args, **kwargs):
        call_order.append("optimize")
        return {"plan": stub_pp, "score": 0.5}
    planner.optimizer.optimize = tracking_optimize

    planner.plan([candidate], pd.DataFrame({"text": ["a"]}), pd.DataFrame())

    assert call_order == ["compile", "optimize"]
