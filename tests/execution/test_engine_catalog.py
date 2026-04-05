"""
M9 CATALOG node tests — T24–T30.
"""
from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, PhysicalImplSpec
from cadenza.common.logical import (
    CatalogNode,
    Plan,
    ScanNode,
    TuneSpec,
)
from cadenza.execution.engine import CadenzaEngine
from cadenza.execution.result import ExecutionError
from tests.execution.conftest import _MockFlatMapOp, _MockMapOp, _make_catalog


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


@pytest.fixture
def rm() -> MagicMock:
    return MagicMock(name="ResourceManager")


# ── T24: CATALOG MAP adds columns ─────────────────────────────────────────────

def test_catalog_map_adds_columns(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="MockOp", input="n0", output_prefix="op_"),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert "op_out" in result.output.columns
    assert list(result.output["op_out"]) == ["x", "x", "x"]
    # Original columns preserved
    assert "id" in result.output.columns


# ── T25: CATALOG params wires columns ────────────────────────────────────────

def test_catalog_params_wired(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="MockOp", input="n0",
                    params={"input": {"col": "text"}}, output_prefix="op_"),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    # The operator received a df with "input" column = original "text" values
    received = op.received_dfs[0]
    assert "input" in received.columns
    assert list(received["input"]) == list(tiny_tables["docs"]["text"])


# ── T26: CATALOG FLAT_MAP expands rows ────────────────────────────────────────

def test_catalog_flat_map_expands_rows(tiny_tables, rm):
    op = _MockFlatMapOp()
    catalog = _make_catalog("FlatOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="FlatOp", input="n0", output_prefix="op_"),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    # 3 input rows × 2 = 6 output rows
    assert len(result.output) == 6
    assert "op_out" in result.output.columns


# ── T27: params passed to operator ───────────────────────────────────────────

def test_catalog_params_passed(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1",
            name="MockOp",
            input="n0",
            params={"labels": ["pos", "neg"], "lang": "ko"},
            output_prefix="op_",
        ),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    params = op.captured_params[0]
    assert params["labels"] == ["pos", "neg"]
    assert params["lang"] == "ko"


# ── T28: tune.value reflected in params ───────────────────────────────────────

def test_catalog_tune_effective_value(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1",
            name="MockOp",
            input="n0",
            tune={
                "router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0), value=1.5),
                "cascade_t0": TuneSpec(default=0.5, range=(0.0, 1.0)),  # uses default
            },
            output_prefix="op_",
        ),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    params = op.captured_params[0]
    assert params["router_p0"] == 1.5   # value, not default
    assert params["cascade_t0"] == 0.5  # default


# ── T29: output_prefix applied ────────────────────────────────────────────────

def test_catalog_output_prefix(tiny_tables, rm):
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="MockOp", input="n0", output_prefix="p_"),
        output="n1",
    )
    result = engine.execute(plan, tiny_tables)
    assert "p_out" in result.output.columns
    assert "out" not in result.output.columns  # raw column renamed


# ── T30: rm=None with CATALOG node raises at execute() start ──────────────────

def test_validate_plan_raises_when_rm_none():
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=None)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(id="n1", name="MockOp", input="n0", output_prefix="op_"),
        output="n1",
    )
    with pytest.raises(ExecutionError, match="rm=None"):
        engine.execute(plan, {"docs": pd.DataFrame({"id": [1]})})


# ── T31: unified params with {"col": "X"} ───────────────────────────────────

def test_catalog_unified_params_col_ref(tiny_tables, rm):
    """New params field with {"col": "X"} works like legacy bind."""
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1", name="MockOp", input="n0",
            params={"input": {"col": "text"}},
            output_prefix="op_",
        ),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    received = op.received_dfs[0]
    assert "input" in received.columns
    assert list(received["input"]) == list(tiny_tables["docs"]["text"])


def test_catalog_unified_params_literal(tiny_tables, rm):
    """Literal params in unified format passed to operator."""
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1", name="MockOp", input="n0",
            params={
                "input": {"col": "text"},
                "labels": ["pos", "neg"],
                "lang": "ko",
            },
            output_prefix="op_",
        ),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    params = op.captured_params[0]
    assert params["labels"] == ["pos", "neg"]
    assert params["lang"] == "ko"


def test_catalog_unified_params_expression(tiny_tables, rm):
    """Expression params (fn call) are evaluated per-row into df columns."""
    op = _MockMapOp()
    catalog = _make_catalog("MockOp", op)
    engine = CadenzaEngine(catalog=catalog, rm=rm)

    plan = _plan(
        ScanNode(id="n0", table="docs"),
        CatalogNode(
            id="n1", name="MockOp", input="n0",
            params={
                "input": {"fn": "lower", "args": [{"col": "text"}]},
            },
            output_prefix="op_",
        ),
        output="n1",
    )
    engine.execute(plan, tiny_tables)

    received = op.received_dfs[0]
    assert "input" in received.columns
    # lower() was applied
    expected = [t.lower() for t in tiny_tables["docs"]["text"]]
    assert list(received["input"]) == expected
