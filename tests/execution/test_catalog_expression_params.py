"""
Tests for expression params in CATALOG operators.

Verifies that operators correctly receive per-row params when
expressions (column refs, fn calls) are used in params.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec, PhysicalImplSpec
from cadenza.common.logical import CatalogNode, ScanNode, Plan
from cadenza.execution.engine import CadenzaEngine
from tests.execution.conftest import _MockMapOp


def _plan(*nodes, output: str) -> Plan:
    return Plan(nodes=list(nodes), output=output)


def _make_catalog(op_name, op_obj, outputs=None, bindings=None):
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name=op_name, op_type="MAP", modality="text", category="ATTRIBUTIVE",
        description=f"test {op_name}",
        bindings=bindings or {"input": "string"},
        outputs=outputs or [ColumnSpec(name="out", dtype="string")],
    ))
    cat.register_physical(PhysicalImplSpec(
        impl_id=f"{op_name}_impl", logical_name=op_name,
        backend="cascade", operator=op_obj,
    ))
    return cat


class TestLiteralParamsInDf:
    """Literal params are broadcast into df columns."""

    def test_string_literal_in_df(self):
        op = _MockMapOp()
        cat = _make_catalog("Op", op)
        engine = CadenzaEngine(catalog=cat, rm=MagicMock())

        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="Op", input="n0",
                        params={"input": {"col": "text"}, "query": "battery"},
                        output_prefix="op_"),
            output="n1",
        )
        tables = {"docs": pd.DataFrame({"text": ["hello", "world"]})}
        engine.execute(plan, tables)

        received_df = op.received_dfs[0]
        assert "query" in received_df.columns
        assert list(received_df["query"]) == ["battery", "battery"]

    def test_list_literal_in_df(self):
        op = _MockMapOp()
        cat = _make_catalog("Op", op)
        engine = CadenzaEngine(catalog=cat, rm=MagicMock())

        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="Op", input="n0",
                        params={"input": {"col": "text"}, "labels": ["A", "B"]},
                        output_prefix="op_"),
            output="n1",
        )
        tables = {"docs": pd.DataFrame({"text": ["hello", "world"]})}
        engine.execute(plan, tables)

        received_df = op.received_dfs[0]
        assert "labels" in received_df.columns
        assert received_df["labels"].iloc[0] == ["A", "B"]
        assert received_df["labels"].iloc[1] == ["A", "B"]


class TestExpressionParamsInDf:
    """Expression params are evaluated per-row into df columns."""

    def test_column_ref_expression(self):
        op = _MockMapOp()
        cat = _make_catalog("Op", op)
        engine = CadenzaEngine(catalog=cat, rm=MagicMock())

        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="Op", input="n0",
                        params={"input": {"col": "text"}, "query": {"col": "desc"}},
                        output_prefix="op_"),
            output="n1",
        )
        tables = {"docs": pd.DataFrame({"text": ["a", "b"], "desc": ["cat", "dog"]})}
        engine.execute(plan, tables)

        received_df = op.received_dfs[0]
        assert "query" in received_df.columns
        # query is per-row from desc column
        assert list(received_df["query"]) == ["cat", "dog"]

    def test_concat_expression(self):
        op = _MockMapOp()
        cat = _make_catalog("Op", op)
        engine = CadenzaEngine(catalog=cat, rm=MagicMock())

        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="Op", input="n0",
                        params={
                            "input": {"col": "text"},
                            "query": {"fn": "concat", "args": ["about: ", {"col": "desc"}]},
                        },
                        output_prefix="op_"),
            output="n1",
        )
        tables = {"docs": pd.DataFrame({"text": ["a", "b"], "desc": ["cat", "dog"]})}
        engine.execute(plan, tables)

        received_df = op.received_dfs[0]
        assert list(received_df["query"]) == ["about: cat", "about: dog"]

    def test_mixed_literal_and_expression(self):
        op = _MockMapOp()
        cat = _make_catalog("Op", op)
        engine = CadenzaEngine(catalog=cat, rm=MagicMock())

        plan = _plan(
            ScanNode(id="n0", table="docs"),
            CatalogNode(id="n1", name="Op", input="n0",
                        params={
                            "input": {"col": "text"},
                            "labels": ["POS", "NEG"],  # literal
                            "query": {"fn": "concat", "args": ["Is this about ", {"col": "topic"}, "?"]},  # expression
                        },
                        output_prefix="op_"),
            output="n1",
        )
        tables = {"docs": pd.DataFrame({"text": ["a", "b"], "topic": ["cats", "dogs"]})}
        engine.execute(plan, tables)

        received_df = op.received_dfs[0]
        # Literal broadcast
        assert received_df["labels"].iloc[0] == ["POS", "NEG"]
        # Expression per-row
        assert list(received_df["query"]) == ["Is this about cats?", "Is this about dogs?"]
