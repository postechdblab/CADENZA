"""
Tests for common/logical.py (M9-0).

Covers:
- TuneSpec: default/value/effective()
- All inline node types
- CatalogNode
- node_inputs()
- topo_order() / cycle detection
- Plan: validation, is_physical(), topo(), JSON roundtrip
"""
from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from cadenza.common.logical import (
    TuneSpec,
    JoinOn,
    SortBy,
    Measure,
    FlatMapEmitFrom,
    FlatMapEmitFn,
    ScanNode,
    ProjectNode,
    FilterNode,
    MapNode,
    FlatMapNode,
    JoinNode,
    SemiJoinNode,
    AntiJoinNode,
    ReduceNode,
    DistinctNode,
    SortNode,
    TopKNode,
    LimitNode,
    UnionNode,
    CatalogNode,
    Plan,
    node_inputs,
    topo_levels,
    topo_order,
)


# ── TuneSpec ──────────────────────────────────────────────────────────────────

class TestTuneSpec:
    def test_effective_returns_default_when_value_is_none(self):
        spec = TuneSpec(default=0.5, range=(0.0, 1.0))
        assert spec.value is None
        assert spec.effective() == 0.5

    def test_effective_returns_value_when_set(self):
        spec = TuneSpec(default=0.5, range=(0.0, 1.0), value=0.8)
        assert spec.effective() == 0.8

    def test_effective_value_zero_is_not_default(self):
        spec = TuneSpec(default=0.5, range=(0.0, 1.0), value=0.0)
        assert spec.effective() == 0.0

    def test_extra_fields_forbidden(self):
        with pytest.raises(ValidationError):
            TuneSpec(default=0.5, range=(0.0, 1.0), unknown=1)

    def test_logical_vs_physical_flag(self):
        logical = TuneSpec(default=1.0, range=(0.0, 2.0))
        physical = TuneSpec(default=1.0, range=(0.0, 2.0), value=1.5)
        assert logical.value is None
        assert physical.value == 1.5


# ── Inline node types ─────────────────────────────────────────────────────────

class TestInlineNodes:
    def test_scan_node(self):
        n = ScanNode(id="n0", table="docs")
        assert n.op == "SCAN"
        assert n.table == "docs"

    def test_project_node(self):
        n = ProjectNode(id="n1", input="n0", keep=["a", "b"], rename={"a": "x"})
        assert n.op == "PROJECT"
        assert n.keep == ["a", "b"]
        assert n.rename == {"a": "x"}

    def test_filter_node_with_tune(self):
        n = FilterNode(
            id="n2",
            input="n1",
            where={"fn": "gt", "args": [{"col": "score"}, {"tune": "threshold"}]},
            tune={"threshold": TuneSpec(default=0.5, range=(0.0, 1.0))},
        )
        assert n.op == "FILTER"
        assert "threshold" in n.tune

    def test_map_node(self):
        n = MapNode(id="n3", input="n2", adds={"full_name": {"fn": "concat", "args": ["first", "last"]}})
        assert n.op == "MAP"

    def test_flat_map_node_from(self):
        emit = FlatMapEmitFrom(**{"as": "item", "from": "items_list"})
        n = FlatMapNode(id="n4", input="n3", emit=emit)
        assert n.op == "FLAT_MAP"
        assert emit.as_ == "item"
        assert emit.from_ == "items_list"

    def test_flat_map_node_fn(self):
        emit = FlatMapEmitFn(**{"as": "token", "fn": "split_regex", "args": ["\\s+"]})
        n = FlatMapNode(id="n5", input="n4", emit=emit)
        assert emit.fn == "split_regex"

    def test_join_node(self):
        on = [JoinOn(left="id", right="doc_id")]
        n = JoinNode(id="n6", left="n0", right="n1", on=on)
        assert n.op == "JOIN"
        assert n.how == "INNER"

    def test_semi_join_node(self):
        on = [JoinOn(left="id", right="id")]
        n = SemiJoinNode(id="n7", left="n0", right="n1", on=on)
        assert n.op == "SEMI_JOIN"

    def test_anti_join_node(self):
        on = [JoinOn(left="id", right="id")]
        n = AntiJoinNode(id="n8", left="n0", right="n1", on=on)
        assert n.op == "ANTI_JOIN"

    def test_reduce_node(self):
        m = Measure(agg="COUNT", output="cnt")
        n = ReduceNode(id="n9", input="n0", group_by=["cat"], measures=[m])
        assert n.op == "REDUCE"

    def test_distinct_node(self):
        n = DistinctNode(id="n10", input="n9", subset=["cat"])
        assert n.op == "DISTINCT"

    def test_sort_node(self):
        n = SortNode(id="n11", input="n10", by=[SortBy(key="score", order="DESC")])
        assert n.op == "SORT"

    def test_topk_node(self):
        n = TopKNode(id="n12", input="n11", by=[SortBy(key="score")], k=10)
        assert n.op == "TOPK"
        assert n.k == 10

    def test_limit_node(self):
        n = LimitNode(id="n13", input="n12", n=100)
        assert n.op == "LIMIT"
        assert n.n == 100

    def test_union_node(self):
        n = UnionNode(
            id="n14",
            inputs=["n0", "n1"],
            **{"schema": ["a", "b"]},
            align={"n0": {"a": "x"}, "n1": {"a": "y"}},
        )
        assert n.op == "UNION"
        assert n.schema_cols == ["a", "b"]

    def test_union_node_requires_two_inputs(self):
        with pytest.raises(ValidationError):
            UnionNode(
                id="n14",
                inputs=["n0"],
                **{"schema": ["a"]},
                align={"n0": {"a": "x"}},
            )


# ── CatalogNode ───────────────────────────────────────────────────────────────

class TestCatalogNode:
    def test_basic(self):
        n = CatalogNode(id="c0", name="OpTextCls", input="n0", output_prefix="cls_")
        assert n.op == "CATALOG"
        assert n.params == {}
        assert n.tune == {}
        assert n.output_prefix == "cls_"

    def test_with_all_fields(self):
        n = CatalogNode(
            id="c1",
            name="OpTextCls",
            input="n0",
            params={"input": {"col": "body"}, "labels": ["pos", "neg"]},
            tune={"router_p0": TuneSpec(default=0.0, range=(-5.0, 5.0), value=0.3)},
            output_prefix="cls_",
        )
        assert n.params["input"] == {"col": "body"}
        assert n.params["labels"] == ["pos", "neg"]
        assert n.tune["router_p0"].value == 0.3
        assert n.output_prefix == "cls_"


# ── Measure validation ────────────────────────────────────────────────────────

class TestMeasure:
    def test_count_requires_output(self):
        m = Measure(agg="COUNT", output="cnt")
        assert m.output == "cnt"

    def test_count_missing_output_raises(self):
        with pytest.raises(ValidationError):
            Measure(agg="COUNT")

    def test_pick_best_requires_score_take_prefix(self):
        m = Measure(agg="PICK_BEST", score="s", take=["a", "b"], output_prefix="best_")
        assert m.agg == "PICK_BEST"

    def test_pick_best_missing_fields_raises(self):
        with pytest.raises(ValidationError):
            Measure(agg="PICK_BEST", score="s")


# ── node_inputs ───────────────────────────────────────────────────────────────

class TestNodeInputs:
    def test_scan_has_no_inputs(self):
        assert node_inputs(ScanNode(id="n0", table="t")) == []

    def test_single_input_nodes(self):
        for node in [
            FilterNode(id="n", input="n0", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            LimitNode(id="n", input="n0", n=5),
            DistinctNode(id="n", input="n0"),
            CatalogNode(id="n", name="Op", input="n0", output_prefix="op_"),
        ]:
            assert node_inputs(node) == ["n0"]

    def test_join_has_two_inputs(self):
        on = [JoinOn(left="id", right="id")]
        n = JoinNode(id="n", left="left_id", right="right_id", on=on)
        assert node_inputs(n) == ["left_id", "right_id"]

    def test_union_has_multiple_inputs(self):
        n = UnionNode(
            id="n",
            inputs=["a", "b", "c"],
            **{"schema": ["x"]},
            align={"a": {}, "b": {}, "c": {}},
        )
        assert node_inputs(n) == ["a", "b", "c"]


# ── topo_order ────────────────────────────────────────────────────────────────

class TestTopoOrder:
    def test_linear_chain(self):
        id_map = {
            "n0": ScanNode(id="n0", table="t"),
            "n1": FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "n2": LimitNode(id="n2", input="n1", n=10),
        }
        order = topo_order(id_map)
        assert order.index("n0") < order.index("n1") < order.index("n2")

    def test_single_node(self):
        id_map = {"n0": ScanNode(id="n0", table="t")}
        assert topo_order(id_map) == ["n0"]

    def test_join_ordering(self):
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "left": ScanNode(id="left", table="a"),
            "right": ScanNode(id="right", table="b"),
            "joined": JoinNode(id="joined", left="left", right="right", on=on),
        }
        order = topo_order(id_map)
        assert order.index("left") < order.index("joined")
        assert order.index("right") < order.index("joined")

    def test_cycle_raises(self):
        # Manually build a cyclic id_map (bypasses Plan validation)
        id_map = {
            "n0": FilterNode(id="n0", input="n1", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "n1": FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "y"}, 1]}),
        }
        with pytest.raises(ValueError, match="Cycle detected"):
            topo_order(id_map)


# ── topo_levels ──────────────────────────────────────────────────────────────

class TestTopoLevels:

    def test_linear_chain(self):
        """A → B → C: 3 levels, 1 node each."""
        id_map = {
            "n0": ScanNode(id="n0", table="t"),
            "n1": FilterNode(id="n1", input="n0", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "n2": LimitNode(id="n2", input="n1", n=10),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 3
        assert levels[0] == ["n0"]
        assert levels[1] == ["n1"]
        assert levels[2] == ["n2"]

    def test_diamond(self):
        """Two SCANs at level 0, JOIN at level 1."""
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "l": ScanNode(id="l", table="a"),
            "r": ScanNode(id="r", table="b"),
            "j": JoinNode(id="j", left="l", right="r", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert set(levels[0]) == {"l", "r"}
        assert levels[1] == ["j"]

    def test_independent_branches_before_join(self):
        """
        SCAN_A → FILTER_A ──┐
                             ├── JOIN
        SCAN_B → FILTER_B ──┘
        """
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "sa": ScanNode(id="sa", table="a"),
            "sb": ScanNode(id="sb", table="b"),
            "fa": FilterNode(id="fa", input="sa", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "fb": FilterNode(id="fb", input="sb", where={"fn": "gt", "args": [{"col": "y"}, 2]}),
            "j":  JoinNode(id="j", left="fa", right="fb", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 3
        assert set(levels[0]) == {"sa", "sb"}
        assert set(levels[1]) == {"fa", "fb"}
        assert levels[2] == ["j"]

    def test_single_node(self):
        id_map = {"n0": ScanNode(id="n0", table="t")}
        levels = topo_levels(id_map)
        assert levels == [["n0"]]

    def test_wide_fan_out(self):
        """SCAN → 4 independent FILTERs."""
        id_map = {
            "s":  ScanNode(id="s", table="t"),
            "fa": FilterNode(id="fa", input="s", where={"fn": "gt", "args": [{"col": "a"}, 1]}),
            "fb": FilterNode(id="fb", input="s", where={"fn": "gt", "args": [{"col": "b"}, 1]}),
            "fc": FilterNode(id="fc", input="s", where={"fn": "gt", "args": [{"col": "c"}, 1]}),
            "fd": FilterNode(id="fd", input="s", where={"fn": "gt", "args": [{"col": "d"}, 1]}),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert levels[0] == ["s"]
        assert set(levels[1]) == {"fa", "fb", "fc", "fd"}

    def test_asymmetric_branches(self):
        """
        SCAN_A → CAT_A ─────────────┐
                                     ├── JOIN
        SCAN_B → FILTER_B → CAT_B ──┘
        """
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "sa":  ScanNode(id="sa", table="a"),
            "sb":  ScanNode(id="sb", table="b"),
            "ca":  CatalogNode(id="ca", name="OpA", input="sa", output_prefix="a_"),
            "fb":  FilterNode(id="fb", input="sb", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "cb":  CatalogNode(id="cb", name="OpB", input="fb", output_prefix="b_"),
            "j":   JoinNode(id="j", left="ca", right="cb", on=on),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 4
        assert set(levels[0]) == {"sa", "sb"}
        assert set(levels[1]) == {"ca", "fb"}
        assert levels[2] == ["cb"]
        assert levels[3] == ["j"]

    def test_union_multiple_inputs(self):
        """3 SCANs → UNION."""
        id_map = {
            "a": ScanNode(id="a", table="t1"),
            "b": ScanNode(id="b", table="t2"),
            "c": ScanNode(id="c", table="t3"),
            "u": UnionNode(
                id="u", inputs=["a", "b", "c"],
                **{"schema": ["x"]}, align={"a": {}, "b": {}, "c": {}},
            ),
        }
        levels = topo_levels(id_map)
        assert len(levels) == 2
        assert set(levels[0]) == {"a", "b", "c"}
        assert levels[1] == ["u"]

    def test_consistent_with_topo_order(self):
        """Flattened topo_levels must be a valid topological order."""
        on = [JoinOn(left="id", right="id")]
        id_map = {
            "l": ScanNode(id="l", table="a"),
            "r": ScanNode(id="r", table="b"),
            "fl": FilterNode(id="fl", input="l", where={"fn": "gt", "args": [{"col": "x"}, 1]}),
            "j": JoinNode(id="j", left="fl", right="r", on=on),
        }
        levels = topo_levels(id_map)
        flat = [nid for level in levels for nid in level]
        assert set(flat) == set(id_map.keys())
        pos = {nid: i for i, nid in enumerate(flat)}
        for nid, node in id_map.items():
            for parent in node_inputs(node):
                assert pos[parent] < pos[nid]


# ── Plan ──────────────────────────────────────────────────────────────────────

def _simple_plan(physical=False) -> Plan:
    tune_val = 0.5 if physical else None
    return Plan(
        nodes=[
            ScanNode(id="n0", table="docs"),
            FilterNode(
                id="n1",
                input="n0",
                where={"fn": "gt", "args": [{"col": "score"}, {"tune": "thr"}]},
                tune={"thr": TuneSpec(default=0.5, range=(0.0, 1.0), value=tune_val)},
            ),
        ],
        output="n1",
    )


class TestPlan:
    def test_valid_plan_constructs(self):
        p = _simple_plan()
        assert len(p.nodes) == 2
        assert p.output == "n1"

    def test_version_field(self):
        p = _simple_plan()
        assert p.version == "cadenza_plan_v1"

    def test_duplicate_ids_raises(self):
        with pytest.raises(ValidationError, match="Duplicate node IDs"):
            Plan(
                nodes=[
                    ScanNode(id="n0", table="t"),
                    LimitNode(id="n0", input="n0", n=5),
                ],
                output="n0",
            )

    def test_missing_output_raises(self):
        with pytest.raises(ValidationError, match="output node"):
            Plan(nodes=[ScanNode(id="n0", table="t")], output="missing")

    def test_missing_input_reference_raises(self):
        with pytest.raises(ValidationError, match="unknown input"):
            Plan(
                nodes=[FilterNode(id="n1", input="ghost", where={"fn": "gt", "args": [{"col": "x"}, 1]})],
                output="n1",
            )

    def test_is_physical_false_when_tune_value_is_none(self):
        p = _simple_plan(physical=False)
        assert p.is_physical() is False

    def test_is_physical_true_when_all_tune_values_set(self):
        p = _simple_plan(physical=True)
        assert p.is_physical() is True

    def test_is_physical_true_for_plan_with_no_tune(self):
        p = Plan(nodes=[ScanNode(id="n0", table="t")], output="n0")
        assert p.is_physical() is True

    def test_topo_order(self):
        p = _simple_plan()
        order = p.topo()
        assert order.index("n0") < order.index("n1")

    def test_to_json_roundtrip(self):
        p = _simple_plan(physical=True)
        s = p.to_json()
        p2 = Plan.from_json(s)
        assert p2.output == p.output
        assert len(p2.nodes) == len(p.nodes)
        assert p2.is_physical() is True

    def test_to_json_excludes_none(self):
        p = Plan(nodes=[ScanNode(id="n0", table="t")], output="n0")
        data = json.loads(p.to_json())
        # None fields should be absent
        assert "value" not in str(data)

    def test_from_json_raw_dict(self):
        raw = {
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {
                    "id": "n1",
                    "op": "CATALOG",
                    "name": "OpTextCls",
                    "input": "n0",
                    "params": {"input": {"col": "body"}, "labels": ["pos", "neg"]},
                    "tune": {"router_p0": {"default": 0.0, "range": [-5.0, 5.0], "value": 0.3}},
                    "output_prefix": "cls_",
                },
            ],
            "output": "n1",
        }
        p = Plan.from_json(json.dumps(raw))
        assert p.output == "n1"
        catalog = p.to_id_map()["n1"]
        assert catalog.op == "CATALOG"
        assert catalog.params["labels"] == ["pos", "neg"]
        assert catalog.tune["router_p0"].effective() == 0.3

    def test_complex_plan_with_join(self):
        on = [JoinOn(left="id", right="doc_id")]
        p = Plan(
            nodes=[
                ScanNode(id="left", table="queries"),
                ScanNode(id="right", table="docs"),
                JoinNode(id="joined", left="left", right="right", on=on),
                LimitNode(id="out", input="joined", n=20),
            ],
            output="out",
        )
        order = p.topo()
        assert order.index("left") < order.index("joined")
        assert order.index("right") < order.index("joined")
        assert order.index("joined") < order.index("out")
