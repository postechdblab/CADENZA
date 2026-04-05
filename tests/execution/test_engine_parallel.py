"""T-PAR-*: Parallel execution of independent nodes."""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import (
    CadenzaCatalog,
    ColumnSpec,
    LogicalOpSpec,
    PhysicalImplSpec,
)
from cadenza.common.logical import (
    CatalogNode,
    FilterNode,
    JoinNode,
    JoinOn,
    LimitNode,
    Plan,
    ScanNode,
    UnionNode,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.result import ExecutionError
from tests.execution.conftest import _MockMapOp


# ── Helpers ──────────────────────────────────────────────────────────────────


class _SlowMockOp:
    """MAP operator that sleeps for `delay` seconds.
    Records thread ID and start/end times for concurrency verification.
    """
    op_type = "MAP"

    def __init__(self, delay: float = 0.2) -> None:
        self.delay = delay
        self.thread_ids: List[int] = []
        self.timings: List[tuple] = []

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        t0 = time.monotonic()
        self.thread_ids.append(threading.current_thread().ident)
        time.sleep(self.delay)
        t1 = time.monotonic()
        self.timings.append((t0, t1))
        return df.assign(out="x"), None


class _FailingMockOp:
    """MAP operator that always raises."""
    op_type = "MAP"

    def execute(self, df: pd.DataFrame, params: Dict[str, Any], rm: Any):
        raise RuntimeError("intentional failure")


def _make_multi_catalog(*ops) -> CadenzaCatalog:
    """Register multiple (name, operator) pairs into one catalog."""
    catalog = CadenzaCatalog()
    for name, op in ops:
        catalog.register_logical(LogicalOpSpec(
            name=name,
            op_type=getattr(op, "op_type", "MAP"),
            modality="text",
            category="ATTRIBUTIVE",
            description=f"mock {name}",
            bindings={"input": "string"},
            outputs=[ColumnSpec(name="out", dtype="string")],
        ))
        catalog.register_physical(PhysicalImplSpec(
            impl_id=f"{name}_impl",
            logical_name=name,
            backend="cascade",
            operator=op,
        ))
    return catalog


def _diamond_plan() -> Plan:
    """SCAN_A → CAT_X, SCAN_B → CAT_Y, [CAT_X, CAT_Y] → JOIN on id."""
    return Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="cx", name="OpX", input="sa", output_prefix="x_"),
        CatalogNode(id="cy", name="OpY", input="sb", output_prefix="y_"),
        JoinNode(id="j", left="cx", right="cy",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")


def _diamond_tables() -> Dict[str, pd.DataFrame]:
    return {
        "left": pd.DataFrame({"id": [1, 2], "text": ["a", "b"]}),
        "right": pd.DataFrame({"id": [2, 3], "text": ["c", "d"]}),
    }


# ── T-PAR-01: Wall time shorter than sequential sum ─────────────────────────

def test_par_01_independent_catalogs_faster():
    """Two independent 0.2s CATALOG nodes in parallel: wall < 0.35s."""
    op_x = _SlowMockOp(delay=0.2)
    op_y = _SlowMockOp(delay=0.2)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))

    t0 = time.monotonic()
    result = CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        _diamond_plan(), _diamond_tables(),
    )
    wall = time.monotonic() - t0

    assert len(result.output) == 1  # id=2 only
    assert wall < 0.35, f"Expected parallel, took {wall:.2f}s"


# ── T-PAR-02: Execution time overlap ────────────────────────────────────────

def test_par_02_catalogs_overlap_in_time():
    """Verify the two operators' execution intervals overlap."""
    op_x = _SlowMockOp(delay=0.2)
    op_y = _SlowMockOp(delay=0.2)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))

    CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        _diamond_plan(), _diamond_tables(),
    )

    assert len(op_x.timings) == 1
    assert len(op_y.timings) == 1
    x_start, x_end = op_x.timings[0]
    y_start, y_end = op_y.timings[0]
    overlap = min(x_end, y_end) - max(x_start, y_start)
    assert overlap > 0.05, f"Expected overlap, got {overlap:.3f}s"


# ── T-PAR-03: Different threads ──────────────────────────────────────────────

def test_par_03_catalogs_different_threads():
    """Independent CATALOG nodes run on different threads."""
    op_x = _SlowMockOp(delay=0.1)
    op_y = _SlowMockOp(delay=0.1)
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))

    CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        _diamond_plan(), _diamond_tables(),
    )

    assert len(op_x.thread_ids) == 1
    assert len(op_y.thread_ids) == 1
    assert op_x.thread_ids[0] != op_y.thread_ids[0]


# ── T-PAR-04: Serial chain — no parallelism ─────────────────────────────────

def test_par_04_serial_chain_no_overlap():
    """SCAN → CAT_A → CAT_B: sequential dependency, no time overlap."""
    op_a = _SlowMockOp(delay=0.05)
    op_b = _SlowMockOp(delay=0.05)
    catalog = _make_multi_catalog(("OpA", op_a), ("OpB", op_b))

    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        CatalogNode(id="ca", name="OpA", input="s", output_prefix="a_"),
        CatalogNode(id="cb", name="OpB", input="ca", output_prefix="b_"),
    ], output="cb")

    result = CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        plan, {"data": pd.DataFrame({"id": [1], "text": ["hello"]})},
    )

    assert "b_out" in result.output.columns
    # a must finish before b starts
    if op_a.timings and op_b.timings:
        assert op_a.timings[0][1] <= op_b.timings[0][0] + 0.01


# ── T-PAR-05: Error propagation ──────────────────────────────────────────────

def test_par_05_error_propagation():
    """One failing independent node raises to the caller."""
    ok_op = _SlowMockOp(delay=0.1)
    fail_op = _FailingMockOp()
    catalog = _make_multi_catalog(("OkOp", ok_op), ("FailOp", fail_op))

    plan = Plan(nodes=[
        ScanNode(id="sa", table="left"),
        ScanNode(id="sb", table="right"),
        CatalogNode(id="ok", name="OkOp", input="sa", output_prefix="ok_"),
        CatalogNode(id="fail", name="FailOp", input="sb", output_prefix="fail_"),
        JoinNode(id="j", left="ok", right="fail",
                 on=[JoinOn(left="id", right="id")]),
    ], output="j")

    with pytest.raises((ExecutionError, RuntimeError)):
        CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
            plan, _diamond_tables(),
        )


# ── T-PAR-06: max_workers=1 still correct ───────────────────────────────────

def test_par_06_max_workers_one_correct():
    """max_workers=1 produces correct results (sequential fallback)."""
    op_x = _MockMapOp()
    op_y = _MockMapOp()
    catalog = _make_multi_catalog(("OpX", op_x), ("OpY", op_y))

    result = CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=1).execute(
        _diamond_plan(), _diamond_tables(),
    )
    assert len(result.output) >= 1


# ── T-PAR-07: Single-node levels use _exec_single ───────────────────────────

def test_par_07_single_node_levels():
    """All-sequential plan: SCAN → FILTER → LIMIT. No threads needed."""
    engine = CadenzaEngine(catalog=CadenzaCatalog(), rm=None, max_workers=4)
    df = pd.DataFrame({"id": [1, 2, 3], "score": [0.3, 0.7, 0.9]})

    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        FilterNode(id="f", input="s", where={"fn": "gt", "args": [{"col": "score"}, 0.5]}),
        LimitNode(id="l", input="f", n=1),
    ], output="l")

    result = engine.execute(plan, {"data": df})
    assert len(result.output) == 1


# ── T-PAR-08: 3-way parallel ────────────────────────────────────────────────

def test_par_08_three_way_parallel():
    """3 independent CATALOG nodes via UNION. Wall < sequential sum."""
    ops = [_SlowMockOp(delay=0.15) for _ in range(3)]
    catalog = _make_multi_catalog(
        ("OpA", ops[0]), ("OpB", ops[1]), ("OpC", ops[2]),
    )

    plan = Plan(nodes=[
        ScanNode(id="s", table="data"),
        CatalogNode(id="ca", name="OpA", input="s", output_prefix="a_"),
        CatalogNode(id="cb", name="OpB", input="s", output_prefix="b_"),
        CatalogNode(id="cc", name="OpC", input="s", output_prefix="c_"),
        UnionNode(id="u", inputs=["ca", "cb", "cc"],
                  **{"schema": ["id", "text", "out"]},
                  align={"ca": {"out": "a_out"}, "cb": {"out": "b_out"}, "cc": {"out": "c_out"}}, all=True),
    ], output="u")

    t0 = time.monotonic()
    result = CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        plan, {"data": pd.DataFrame({"id": [1], "text": ["x"]})},
    )
    wall = time.monotonic() - t0

    assert len(result.output) == 3  # 3 UNION branches
    assert wall < 0.30, f"Expected 3-way parallel, took {wall:.2f}s"


# ── T-PAR-09: Parallel vs sequential result equality ────────────────────────

def test_par_09_result_matches_sequential():
    """Same plan with max_workers=1 and max_workers=4 produce identical output."""
    tables = _diamond_tables()

    cat_seq = _make_multi_catalog(("OpX", _MockMapOp()), ("OpY", _MockMapOp()))
    cat_par = _make_multi_catalog(("OpX", _MockMapOp()), ("OpY", _MockMapOp()))

    plan = _diamond_plan()
    r_seq = CadenzaEngine(catalog=cat_seq, rm=MagicMock(), max_workers=1).execute(plan, tables)
    r_par = CadenzaEngine(catalog=cat_par, rm=MagicMock(), max_workers=4).execute(plan, tables)

    pd.testing.assert_frame_equal(
        r_seq.output.sort_values("id").reset_index(drop=True),
        r_par.output.sort_values("id").reset_index(drop=True),
    )


# ── T-PAR-10: Stats completeness ────────────────────────────────────────────

def test_par_10_stats_complete():
    """All nodes appear in stats after parallel execution."""
    catalog = _make_multi_catalog(("OpX", _MockMapOp()), ("OpY", _MockMapOp()))

    result = CadenzaEngine(catalog=catalog, rm=MagicMock(), max_workers=4).execute(
        _diamond_plan(), _diamond_tables(),
    )

    stat_ids = {s.node_id for s in result.stats}
    assert stat_ids == {"sa", "sb", "cx", "cy", "j"}
