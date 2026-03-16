"""
T-PPS-* — PhysicalPlan data structure tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cadenza.common.logical import Plan, ScanNode
from cadenza.common.physical import PhysicalPlan


def _simple_plan(output: str = "n0") -> Plan:
    return Plan(nodes=[ScanNode(id="n0", table="docs")], output=output)


# ── T-PPS-01 ──────────────────────────────────────────────────────────────────

def test_pps_01_output_defaults_to_plan_output():
    plan = _simple_plan("n0")
    pp = PhysicalPlan(plan=plan)
    assert pp.output == "n0"
    assert pp.output == plan.output


def test_pps_01_explicit_output_overrides():
    plan = _simple_plan("n0")
    pp = PhysicalPlan(plan=plan, output="explicit")
    assert pp.output == "explicit"


def test_pps_01_empty_output_falls_back_to_plan():
    plan = _simple_plan("n0")  # plan.output == "n0"
    pp = PhysicalPlan(plan=plan, output="")
    assert pp.output == "n0"


# ── T-PPS-02 ──────────────────────────────────────────────────────────────────

def test_pps_02_router_fns_per_node_are_independent():
    plan = _simple_plan()
    calls: list[str] = []

    def fn1(df: pd.DataFrame) -> np.ndarray:
        calls.append("fn1")
        return np.ones(len(df))

    def fn2(df: pd.DataFrame) -> np.ndarray:
        calls.append("fn2")
        return np.zeros(len(df))

    pp = PhysicalPlan(plan=plan, router_fns={"n1": fn1, "n2": fn2})

    assert pp.router_fns["n1"] is fn1
    assert pp.router_fns["n2"] is fn2

    df = pd.DataFrame({"x": [10, 20, 30]})
    result1 = pp.router_fns["n1"](df)
    result2 = pp.router_fns["n2"](df)

    assert calls == ["fn1", "fn2"]
    np.testing.assert_array_equal(result1, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(result2, [0.0, 0.0, 0.0])


def test_pps_02_router_fns_default_empty():
    plan = _simple_plan()
    pp = PhysicalPlan(plan=plan)
    assert pp.router_fns == {}


def test_pps_02_router_fns_nodes_independent_callables():
    """Two nodes with the same function object must remain independent entries."""
    plan = _simple_plan()
    shared_fn = lambda df: np.full(len(df), 0.5)
    pp = PhysicalPlan(plan=plan, router_fns={"nA": shared_fn, "nB": shared_fn})
    assert pp.router_fns["nA"] is pp.router_fns["nB"]  # same object is fine
    assert "nA" in pp.router_fns
    assert "nB" in pp.router_fns
