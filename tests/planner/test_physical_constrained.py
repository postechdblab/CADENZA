"""
T-PPC-* — Constrained BO mode tests (PhysicalPlanOptimizer + PhysicalPlanner).
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import (
    CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec,
)
from cadenza.catalog.physical_operator import (
    AlwaysStage, FnBackend, PhysicalOperator,
)
from cadenza.common.logical import (
    CatalogNode, JoinNode, JoinOn, Plan, ScanNode, TuneSpec,
)
from cadenza.common.physical import PhysicalPlan
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.optimizer import PhysicalPlanOptimizer
from cadenza.planner.physical.physical_planner import PhysicalPlanner


# ── Helpers ───────────────────────────────────────────────────────────────────

def _identity_fn(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(out="x")


def _make_pp_with_tune() -> PhysicalPlan:
    node = CatalogNode(
        id="n1", name="OpA", input="n0", output_prefix="op_",
        tune={"cascade_t0": TuneSpec(default=0.5, range=(0.0, 1.0))},
    )
    plan = Plan(nodes=[ScanNode(id="n0", table="docs"), node], output="n1")
    return PhysicalPlan(plan=plan)


def _mock_rm():
    rm = MagicMock()
    profile = MagicMock()
    profile.total_cost_usd = 0.001

    @contextmanager
    def _track():
        t = MagicMock()
        t.profile.return_value = profile
        yield t

    rm.track_cost = _track
    return rm


def _make_optimizer(*, latency_max=None, cost_max=None, bo_n_trials=4):
    cfg = PhysicalConfig(
        bo_n_trials=bo_n_trials,
        latency_max=latency_max,
        cost_max=cost_max,
        safety_margin=1.0,    # disable margin for deterministic comparisons
        concurrency_factor=1.0,
    )
    engine = MagicMock()
    engine.execute.return_value = MagicMock(output=pd.DataFrame({"out": ["x"]}))
    return PhysicalPlanOptimizer(config=cfg, engine=engine, rm=_mock_rm())


# ── T-PPO-SAMPLER: scalar tuner sampler switch (ablation experiment 1) ────────

@pytest.mark.parametrize("sampler", ["bo", "random", "sobol", "grid"])
def test_scalar_sampler_switch_completes(sampler):
    """Every tuner sampler runs the full budget on the same space and selects a
    trial — apples-to-apples BO-vs-baselines (exp 1)."""
    cfg = PhysicalConfig(bo_n_trials=6, bo_sampler=sampler)
    engine = MagicMock()
    engine.execute.return_value = MagicMock(output=pd.DataFrame({"out": ["x"]}))
    opt = PhysicalPlanOptimizer(config=cfg, engine=engine, rm=_mock_rm())

    counter = {"i": 0}

    def fake_eval(pp, val, gt, *, tables=None):
        counter["i"] += 1
        return {
            "quality": 0.5 + 0.02 * counter["i"], "cost": 0.01, "latency": 1.0,
            "cost_full": 0.1, "latency_full": 5.0,
        }

    opt._evaluate_plan = fake_eval
    val_df = pd.DataFrame({"text": ["a"] * 5})
    gt_df = pd.DataFrame({"label": [1] * 5})
    result = opt.optimize(_make_pp_with_tune(), val_df, gt_df)

    assert len(result["history"]) == 6
    assert result["selected_trial_id"] >= 0
    assert result["objective_term"] == "scalar"


# ── T-PPC-01: extrapolation math ─────────────────────────────────────────────

def test_ppc_01_extrapolate_linear_in_full_size():
    opt = _make_optimizer(latency_max=10.0, cost_max=0.5)
    # Sample: 1s wall (no LLM), $0.01. M/N = 10.
    cost_full, lat_full = opt._extrapolate(
        wall_time=1.0, actual_llm_runtime=0.0,
        estimated_llm_latency=0.0, cost_sample=0.01,
        sample_size=10, full_size=100,
    )
    assert cost_full == pytest.approx(0.10)
    assert lat_full == pytest.approx(10.0)


def test_ppc_01_extrapolate_llm_concurrency():
    """LLM portion is divided by concurrency_factor; local portion is not."""
    opt = _make_optimizer()
    opt.config.concurrency_factor = 4.0
    # Sample: wall=2s, LLM actual=1.5s (cached fast), LLM estimated=1.0s, local = 0.5s.
    cost_full, lat_full = opt._extrapolate(
        wall_time=2.0, actual_llm_runtime=1.5,
        estimated_llm_latency=1.0, cost_sample=0.0,
        sample_size=10, full_size=100,
    )
    # local_full = 0.5 * 10 = 5.0; llm_full = 1.0 * 10 / 4 = 2.5
    assert lat_full == pytest.approx(5.0 + 2.5)


def test_ppc_01_extrapolate_safety_margin_latency_only():
    """safety_margin applies only to latency; cost is deterministic."""
    opt = _make_optimizer()
    opt.config.safety_margin = 1.5
    cost_full, lat_full = opt._extrapolate(
        wall_time=1.0, actual_llm_runtime=0.0,
        estimated_llm_latency=0.0, cost_sample=0.01,
        sample_size=10, full_size=100,
    )
    assert cost_full == pytest.approx(0.10)   # no margin on cost
    assert lat_full == pytest.approx(15.0)    # margin only on latency


# ── T-PPC-01b: join-aware effective full size ────────────────────────────────

def _make_join_pp() -> PhysicalPlan:
    """SCAN(left) ─┐
                   JOIN ─→ CATALOG(OpJoin)
       SCAN(right)─┘
    """
    left = ScanNode(id="L", table="left")
    right = ScanNode(id="R", table="right")
    join = JoinNode(id="J", left="L", right="R", on=[JoinOn(left="a", right="b")])
    cat = CatalogNode(id="C", name="OpJoin", input="J", output_prefix="op_")
    plan = Plan(nodes=[left, right, join, cat], output="C")
    return PhysicalPlan(plan=plan)


def test_ppc_01b_join_effective_full_size_is_multiplicative():
    """The CATALOG above a JOIN scales with the PRODUCT of the two input
    tables' growth (cartesian work), not the max-table linear scale."""
    opt = _make_optimizer()
    pp = _make_join_pp()

    val_df = pd.DataFrame({"x": range(10)})              # sample = 10
    tables = {
        "left": pd.DataFrame({"x": range(50)}),         # 5×
        "right": pd.DataFrame({"y": range(40)}),        # 4×
    }
    # The join CATALOG evaluates the sampled cartesian: rows_in = 10×10 = 100.
    cascade_stats = {"C": [{"role": "general_purpose", "rows_in": 100}]}

    eff = opt._effective_full_size(pp, val_df, tables, cascade_stats)
    # node scale(C) = scale(J) = scale(L)·scale(R) = 5·4 = 20
    # eff_scale = (100·20)/100 = 20 ; eff_full_size = 10·20 = 200
    assert eff == pytest.approx(200.0)
    # Sanity: the old linear max-table size would have been 50 — 4× too small.
    assert opt._full_data_size(val_df, tables) == 50


def test_ppc_01b_filter_plan_stays_linear():
    """A non-join plan collapses back to len(full)/len(val_df) linear scale."""
    opt = _make_optimizer()
    pp = _make_pp_with_tune()  # ScanNode(docs) → CATALOG(OpA)

    val_df = pd.DataFrame({"text": range(10)})
    tables = {"docs": pd.DataFrame({"text": range(70)})}  # 7×
    cascade_stats = {"n1": [{"role": "general_purpose", "rows_in": 10}]}

    eff = opt._effective_full_size(pp, val_df, tables, cascade_stats)
    assert eff == pytest.approx(70.0)  # 10 × 7, same as linear


# ── T-PPC-02: constrained mode auto-promotion ────────────────────────────────

def test_ppc_02_auto_promote_to_constrained():
    """Setting latency_max or cost_max promotes objective_term internally."""
    pp = _make_pp_with_tune()
    opt = _make_optimizer(latency_max=100.0, cost_max=1.0, bo_n_trials=2)

    def fake_eval(trial_pp, val_df, gt_df, *, tables=None):
        return {
            "quality": 0.7, "cost": 0.01, "latency": 1.0,
            "cost_full": 0.5, "latency_full": 50.0,
        }
    opt._evaluate_plan = fake_eval

    val_df = pd.DataFrame({"text": ["a"] * 5})
    gt_df = pd.DataFrame({"label": [1] * 5})
    result = opt.optimize(pp, val_df, gt_df)
    assert result["objective_term"] == "constrained"
    assert result["feasible"] is True


# ── T-PPC-03: feasibility-first trial selection ──────────────────────────────

def test_ppc_03_picks_feasible_trial_over_higher_q_infeasible():
    """Native constrained selection is feasibility-first: the feasible trial
    wins over a higher-Q infeasible one (latency 20s > 10s limit), regardless
    of the Q gap — Optuna's best_trial only ranks among feasible trials.
    """
    pp = _make_pp_with_tune()
    opt = _make_optimizer(latency_max=10.0, cost_max=1.0, bo_n_trials=2)

    seq = iter([
        # Trial 0: Q=0.9 but latency_full=20s > 10 → infeasible
        {"quality": 0.9, "cost": 0.01, "latency": 1.0,
         "cost_full": 0.1, "latency_full": 20.0},
        # Trial 1: Q=0.6 with latency_full=5s ≤ 10 → feasible
        {"quality": 0.6, "cost": 0.01, "latency": 1.0,
         "cost_full": 0.1, "latency_full": 5.0},
    ])

    def fake_eval(trial_pp, val_df, gt_df, *, tables=None):
        return next(seq)
    opt._evaluate_plan = fake_eval

    val_df = pd.DataFrame({"text": ["a"] * 5})
    gt_df = pd.DataFrame({"label": [1] * 5})
    result = opt.optimize(pp, val_df, gt_df)

    assert result["feasible"] is True
    assert result["metrics"]["quality"] == pytest.approx(0.6)
    assert result["metrics"]["latency_full"] == pytest.approx(5.0)


# ── T-PPC-04: no feasible trial — fall back to closest-to-feasible ───────────

def test_ppc_04_no_feasible_falls_back_to_min_violation():
    """When no trial is feasible, Optuna's best_trial raises, so we fall back
    to the trial with the smallest total relative violation (closest to
    feasible) — here trial 1 (15s overrun) over trial 0 (100s overrun),
    even though trial 0 has higher Q.
    """
    pp = _make_pp_with_tune()
    opt = _make_optimizer(latency_max=10.0, cost_max=1.0, bo_n_trials=2)

    seq = iter([
        # Trial 0: latency violation = 90
        {"quality": 0.8, "cost": 0.01, "latency": 1.0,
         "cost_full": 0.1, "latency_full": 100.0},
        # Trial 1: latency violation = 5 (closer to feasible)
        {"quality": 0.3, "cost": 0.01, "latency": 1.0,
         "cost_full": 0.1, "latency_full": 15.0},
    ])

    def fake_eval(trial_pp, val_df, gt_df, *, tables=None):
        return next(seq)
    opt._evaluate_plan = fake_eval

    val_df = pd.DataFrame({"text": ["a"] * 5})
    gt_df = pd.DataFrame({"label": [1] * 5})
    result = opt.optimize(pp, val_df, gt_df)

    assert result["feasible"] is False
    # Closest-to-feasible == trial 1
    assert result["metrics"]["latency_full"] == pytest.approx(15.0)


# ── T-PPC-05: plan-level selection is feasibility-first ──────────────────────

def _make_catalog() -> CadenzaCatalog:
    op = PhysicalOperator(stages=[
        AlwaysStage(role="general_purpose", backend=FnBackend(fn=_identity_fn)),
    ])
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpA", op_type="MAP", modality="text",
        category="ATTRIBUTIVE", description="test",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="out", dtype="string")],
    ))
    cat.register_physical(PhysicalImplSpec(
        impl_id="OpA_impl", logical_name="OpA",
        backend="cascade", operator=op,
    ))
    return cat


def test_ppc_05_plan_level_picks_highest_score():
    """Plan-level selection is feasibility-first: the low-Q *feasible* plan
    wins over the high-Q *infeasible* one, even though the latter has the
    higher (penalty-free) score. Feasibility is enforced at the plan level,
    not folded into the score.
    """
    catalog = _make_catalog()
    config = PhysicalConfig(
        bo_n_trials=1, router_strategy="random",
        latency_max=10.0, cost_max=1.0,
        safety_margin=1.0, concurrency_factor=1.0,
    )
    planner = PhysicalPlanner(catalog=catalog, config=config, rm=MagicMock())

    # Stub optimizer.optimize to return two distinct results in order
    results = [
        # Plan 0: high Q but infeasible
        {
            "plan": PhysicalPlan(plan=Plan(nodes=[
                ScanNode(id="n0", table="docs"),
                CatalogNode(id="p0", name="OpA", input="n0", output_prefix="op_"),
            ], output="p0")),
            "score": 0.9,
            "metrics": {"quality": 0.9, "cost": 0.0, "latency": 0.0,
                        "cost_full": 0.0, "latency_full": 99.0},
            "history": [], "pareto_set": [], "hv_curve": [],
            "selected_trial_id": 0,
            "feasible": False,
            "violations": {"latency": 89.0, "cost": 0.0},
            "objective_term": "constrained",
        },
        # Plan 1: lower Q but feasible
        {
            "plan": PhysicalPlan(plan=Plan(nodes=[
                ScanNode(id="n0", table="docs"),
                CatalogNode(id="p1", name="OpA", input="n0", output_prefix="op_"),
            ], output="p1")),
            "score": 0.5,
            "metrics": {"quality": 0.5, "cost": 0.0, "latency": 0.0,
                        "cost_full": 0.0, "latency_full": 5.0},
            "history": [], "pareto_set": [], "hv_curve": [],
            "selected_trial_id": 0,
            "feasible": True,
            "violations": {"latency": -5.0, "cost": 0.0},
            "objective_term": "constrained",
        },
    ]

    # Patch the planner's compiler & optimizer
    planner.compiler.compile_plans = MagicMock(
        return_value=[r["plan"] for r in results]
    )
    seq = iter(results)
    planner.optimizer.optimize = MagicMock(side_effect=lambda *a, **k: next(seq))

    val_df = pd.DataFrame({"text": ["a"] * 5})
    gt_df = pd.DataFrame({"label": [1] * 5})
    candidates = [r["plan"].plan for r in results]
    winner = planner.plan(
        candidates=candidates,
        validation_data=val_df,
        ground_truth_data=gt_df,
    )
    # Feasibility-first: plan 1 (feasible, score=0.5) wins over plan 0
    # (infeasible, score=0.9). The higher score does not override feasibility.
    assert planner.last_best_idx == 1
    assert winner is results[1]["plan"]
