"""
T-PPO-* — PhysicalPlanOptimizer tests.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    FnBackend,
    PhysicalOperator,
    ScoreStage,
)
from cadenza.common.logical import CatalogNode, Plan, ScanNode, TuneSpec
from cadenza.common.params import FloatParamSpec
from cadenza.common.physical import PhysicalPlan
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.optimizer import PhysicalPlanOptimizer


# ── Helpers ───────────────────────────────────────────────────────────────────

def _identity_fn(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(out="x", score=0.9)


def _make_pp_with_tune() -> PhysicalPlan:
    """PhysicalPlan with a single CATALOG node that has router_p0 + cascade_t0."""
    node = CatalogNode(
        id="n1",
        name="OpA",
        input="n0",
        output_prefix="op_",
        tune={
            "router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0)),
            "cascade_t0": TuneSpec(default=0.5, range=(0.0, 1.0)),
        },
    )
    plan = Plan(
        nodes=[ScanNode(id="n0", table="docs"), node],
        output="n1",
    )
    return PhysicalPlan(plan=plan)


def _make_pp_no_tune() -> PhysicalPlan:
    """PhysicalPlan with a CATALOG node that has no tune parameters."""
    plan = Plan(
        nodes=[
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="OpA", input="n0", output_prefix="op_"),
        ],
        output="n1",
    )
    return PhysicalPlan(plan=plan)


def _make_mock_rm():
    mock_rm = MagicMock()
    mock_profile = MagicMock()
    mock_profile.total_cost_usd = 0.001

    @contextmanager
    def _track():
        tracker = MagicMock()
        tracker.profile.return_value = mock_profile
        yield tracker

    mock_rm.track_cost = _track
    return mock_rm


def _make_optimizer(
    bo_n_trials: int = 3,
    objective_term: str = "scalar",
    evaluate_returns: dict | None = None,
) -> PhysicalPlanOptimizer:
    mock_engine = MagicMock()
    mock_engine.execute.return_value = MagicMock(output=pd.DataFrame({"out": ["x"]}))

    config = PhysicalConfig(
        bo_n_trials=bo_n_trials,
        objective_term=objective_term,
        w_quality=1.0,
        w_cost=0.3,
        w_latency=0.3,
    )
    opt = PhysicalPlanOptimizer(config=config, engine=mock_engine, rm=_make_mock_rm())
    if evaluate_returns is not None:
        opt._evaluate_plan = MagicMock(return_value=evaluate_returns)
    return opt


# ── T-PPO-01 ──────────────────────────────────────────────────────────────────

def test_ppo_01_collect_param_space_catalog_nodes_only():
    """_collect_param_space returns CATALOG nodes with tune only."""
    pp = _make_pp_with_tune()
    opt = _make_optimizer()
    space_map = opt._collect_param_space(pp)

    assert "n1" in space_map
    assert "n0" not in space_map  # ScanNode excluded

    params = space_map["n1"]
    assert "router_p0" in params
    assert "cascade_t0" in params
    assert isinstance(params["router_p0"], FloatParamSpec)
    assert params["router_p0"].low == -5.0
    assert params["router_p0"].high == 5.0
    assert params["cascade_t0"].low == 0.0
    assert params["cascade_t0"].high == 1.0


def test_ppo_01_collect_param_space_empty_tune_excluded():
    """CATALOG node with empty tune dict is excluded from space_map."""
    pp = _make_pp_no_tune()
    opt = _make_optimizer()
    space_map = opt._collect_param_space(pp)
    assert space_map == {}


# ── T-PPO-02 ──────────────────────────────────────────────────────────────────

def test_ppo_02_sorted_router_param_keys_ordered():
    params = {
        "router_p2": FloatParamSpec(low=-5, high=5),
        "router_p0": FloatParamSpec(low=-5, high=5),
        "cascade_t0": FloatParamSpec(low=0, high=1),
        "router_p1": FloatParamSpec(low=-5, high=5),
    }
    opt = _make_optimizer()
    keys = opt._sorted_router_param_keys(params)
    assert keys == ["router_p0", "router_p1", "router_p2"]


def test_ppo_02_sorted_router_param_keys_excludes_non_router():
    params = {
        "router_p0": FloatParamSpec(low=-5, high=5),
        "cascade_t0": FloatParamSpec(low=0, high=1),
    }
    opt = _make_optimizer()
    keys = opt._sorted_router_param_keys(params)
    assert keys == ["router_p0"]
    assert "cascade_t0" not in keys


def test_ppo_02_sorted_router_param_keys_empty():
    opt = _make_optimizer()
    assert opt._sorted_router_param_keys({}) == []
    assert opt._sorted_router_param_keys({"cascade_t0": FloatParamSpec(low=0, high=1)}) == []


# ── T-PPO-03 ──────────────────────────────────────────────────────────────────

def test_ppo_03_apply_optuna_params_sets_tune_value():
    """_apply_optuna_params returns new plan with TuneSpec.value set correctly."""
    pp = _make_pp_with_tune()
    opt = _make_optimizer()

    flat_params = {
        "n1__router_p0": 2.5,
        "n1__cascade_t0": 0.7,
    }
    new_pp = opt._apply_optuna_params(pp, flat_params)

    catalog_node = next(n for n in new_pp.plan.nodes if n.id == "n1")
    assert catalog_node.tune["router_p0"].value == pytest.approx(2.5)
    assert catalog_node.tune["cascade_t0"].value == pytest.approx(0.7)


def test_ppo_03_apply_optuna_params_unknown_key_ignored():
    """Keys without '__' separator or unknown node/param are silently ignored."""
    pp = _make_pp_with_tune()
    opt = _make_optimizer()

    flat_params = {
        "n1__router_p0": 1.0,
        "UNKNOWN__param": 9.9,    # unknown node
        "no_separator": 0.0,       # no '__'
    }
    new_pp = opt._apply_optuna_params(pp, flat_params)
    catalog_node = next(n for n in new_pp.plan.nodes if n.id == "n1")
    assert catalog_node.tune["router_p0"].value == pytest.approx(1.0)


# ── T-PPO-04 ──────────────────────────────────────────────────────────────────

def test_ppo_04_apply_optuna_params_original_plan_immutable():
    """_apply_optuna_params must NOT mutate the original PhysicalPlan."""
    pp = _make_pp_with_tune()
    original_node = next(n for n in pp.plan.nodes if n.id == "n1")
    # Capture original defaults
    orig_rp0_value = original_node.tune["router_p0"].value  # None
    orig_ct0_value = original_node.tune["cascade_t0"].value  # None

    opt = _make_optimizer()
    opt._apply_optuna_params(pp, {"n1__router_p0": 3.0, "n1__cascade_t0": 0.8})

    # Original plan must be unchanged
    assert original_node.tune["router_p0"].value == orig_rp0_value
    assert original_node.tune["cascade_t0"].value == orig_ct0_value


# ── T-PPO-05 ──────────────────────────────────────────────────────────────────

def test_ppo_05_build_router_warmup_trials_three_patterns():
    """_build_router_warmup_trials produces exactly 3 distinct warmup patterns."""
    pp = _make_pp_with_tune()
    opt = _make_optimizer()

    space_map = opt._collect_param_space(pp)
    default_map = opt._collect_default_param_values(pp)

    warmups = opt._build_router_warmup_trials(space_map, default_map)

    # Should produce 3 patterns (uniform, all_cheap, slight_expensive)
    assert len(warmups) == 3
    # Each warmup is a flat dict with all params
    for w in warmups:
        assert "n1__router_p0" in w
        assert "n1__cascade_t0" in w


def test_ppo_05_build_router_warmup_trials_no_router_params():
    """No router_p* params → empty warmups list."""
    node = CatalogNode(
        id="n1",
        name="OpA",
        input="n0",
        output_prefix="op_",
        tune={"cascade_t0": TuneSpec(default=0.5, range=(0.0, 1.0))},
    )
    plan = Plan(nodes=[ScanNode(id="n0", table="docs"), node], output="n1")
    pp = PhysicalPlan(plan=plan)
    opt = _make_optimizer()

    space_map = opt._collect_param_space(pp)
    default_map = opt._collect_default_param_values(pp)
    warmups = opt._build_router_warmup_trials(space_map, default_map)
    assert warmups == []


# ── T-PPO-06 ──────────────────────────────────────────────────────────────────

def test_ppo_06_optimize_scalar_returns_best_trial():
    """optimize with objective_term=scalar returns highest weighted-utility plan."""
    pp = _make_pp_with_tune()

    call_idx = {"n": 0}
    quality_sequence = [0.3, 0.8, 0.5]  # trial 1 best

    def fake_evaluate(trial_pp, val_df, gt_df, *, tables=None):
        i = call_idx["n"] % len(quality_sequence)
        call_idx["n"] += 1
        return {"quality": quality_sequence[i], "cost": 0.001, "latency": 0.1}

    opt = _make_optimizer(bo_n_trials=3)
    opt._evaluate_plan = fake_evaluate

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [1, 0]})

    result = opt.optimize(pp, val_df, gt_df)

    assert "plan" in result
    assert "score" in result
    assert "history" in result
    assert "pareto_set" in result
    assert "hv_curve" in result
    assert isinstance(result["plan"], PhysicalPlan)
    assert result["score"] > -1e18  # some finite score


# ── T-PPO-07 ──────────────────────────────────────────────────────────────────

def test_ppo_07_optimize_pareto_hv_returns_plan_and_curve():
    """optimize with objective_term=pareto_hv returns HV curve and pareto_set."""
    pp = _make_pp_with_tune()

    def fake_evaluate(trial_pp, val_df, gt_df, *, tables=None):
        return {"quality": 0.7, "cost": 0.002, "latency": 0.2}

    opt = _make_optimizer(bo_n_trials=3, objective_term="pareto_hv")
    opt._evaluate_plan = fake_evaluate

    val_df = pd.DataFrame({"text": ["a"]})
    gt_df = pd.DataFrame({"label": [1]})

    result = opt.optimize(pp, val_df, gt_df)

    assert isinstance(result["plan"], PhysicalPlan)
    assert isinstance(result["hv_curve"], list)
    assert isinstance(result["pareto_set"], list)
    assert len(result["hv_curve"]) > 0


# ── T-PPO-08 ──────────────────────────────────────────────────────────────────

def test_ppo_08_no_tunable_params_skips_bo():
    """If no CATALOG nodes have tune entries, BO is skipped but a single eval runs."""
    pp = _make_pp_no_tune()
    opt = _make_optimizer(bo_n_trials=5)
    mock_eval = MagicMock(return_value={"quality": 0.9, "cost": 0.0, "latency": 0.0})
    opt._evaluate_plan = mock_eval

    val_df = pd.DataFrame({"text": ["a"]})
    gt_df = pd.DataFrame({"label": [1]})

    result = opt.optimize(pp, val_df, gt_df)

    # BO should be skipped → _evaluate_plan called exactly once for baseline eval
    mock_eval.assert_called_once()
    # Original plan returned with actual quality score
    assert result["plan"] is pp
    assert result["score"] > 0.0  # quality=0.9 → positive score
    assert result["history"] == []


# ── T-PPO-09 ──────────────────────────────────────────────────────────────────

def test_ppo_09_evaluate_plan_failure_returns_worst_case_metrics():
    """If plan execution raises, _evaluate_plan returns worst-case metrics."""
    pp = _make_pp_with_tune()
    mock_engine = MagicMock()
    mock_engine.execute.side_effect = RuntimeError("simulated engine crash")

    config = PhysicalConfig(bo_n_trials=1)
    opt = PhysicalPlanOptimizer(config=config, engine=mock_engine, rm=_make_mock_rm())

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [0, 1]})

    metrics = opt._evaluate_plan(pp, val_df, gt_df)

    assert metrics["quality"] == 0.0
    assert metrics["cost"] == float("inf")
    assert metrics["latency"] == float("inf")


# ── T-PPO-10: Early termination ─────────────────────────────────────────────

def test_ppo_10_early_stop_scalar_all_zero_quality():
    """Scalar: if all startup trials produce Q=0, remaining trials are skipped."""
    pp = _make_pp_with_tune()

    call_count = {"n": 0}

    def fake_evaluate(trial_pp, val_df, gt_df, *, tables=None):
        call_count["n"] += 1
        return {"quality": 0.0, "cost": 0.0, "latency": 0.1}

    opt = _make_optimizer(bo_n_trials=20)
    opt._evaluate_plan = fake_evaluate

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [1, 0]})

    result = opt.optimize(pp, val_df, gt_df)

    # Should stop well before 20 trials (after ~3 startup trials)
    assert call_count["n"] <= 5, (
        f"Expected early stop but ran {call_count['n']} trials"
    )
    assert result["score"] < 0


def test_ppo_10_early_stop_scalar_nonzero_continues():
    """Scalar: if at least one startup trial has Q>0, all trials run."""
    pp = _make_pp_with_tune()

    call_count = {"n": 0}

    def fake_evaluate(trial_pp, val_df, gt_df, *, tables=None):
        call_count["n"] += 1
        # Third trial produces Q > 0
        q = 0.8 if call_count["n"] == 3 else 0.0
        return {"quality": q, "cost": 0.0, "latency": 0.1}

    opt = _make_optimizer(bo_n_trials=10)
    opt._evaluate_plan = fake_evaluate

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [1, 0]})

    result = opt.optimize(pp, val_df, gt_df)

    # Should run all 10 trials since Q > 0 was observed
    assert call_count["n"] == 10


def test_ppo_10_early_stop_pareto_all_zero_quality():
    """Pareto: if all startup trials produce Q=0, remaining trials are skipped."""
    pp = _make_pp_with_tune()

    call_count = {"n": 0}

    def fake_evaluate(trial_pp, val_df, gt_df, *, tables=None):
        call_count["n"] += 1
        return {"quality": 0.0, "cost": 0.0, "latency": 0.1}

    opt = _make_optimizer(bo_n_trials=20, objective_term="pareto_hv")
    opt._evaluate_plan = fake_evaluate

    val_df = pd.DataFrame({"text": ["a", "b"]})
    gt_df = pd.DataFrame({"label": [1, 0]})

    result = opt.optimize(pp, val_df, gt_df)

    # Should stop well before 20 trials
    assert call_count["n"] <= 5, (
        f"Expected early stop but ran {call_count['n']} trials"
    )
