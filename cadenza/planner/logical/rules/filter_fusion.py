"""
planner/logical/rules/filter_fusion.py
───────────────────────────────────────────
FilterFusionRule — merge two consecutive FILTER nodes into one.

  FILTER(pred_A) → FILTER(pred_B)  ==>  FILTER(AND(pred_A, pred_B))

The merged node keeps the downstream (second) FILTER's id so that all
downstream references remain valid. The upstream (first) FILTER is removed.

Condition: always applicable when two FILTER nodes are adjacent.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from cadenza.common.logical import FilterNode, Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


class FilterFusionRule(TransformRule):
    """Merge two adjacent FILTER nodes into one combined FILTER."""

    is_exact = True

    def applicable_nodes(self, plan, oracle, catalog):
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op != "FILTER":
                continue
            upstream = id_map.get(node.input)
            if upstream is not None and upstream.op == "FILTER":
                result.append(node.id)   # trigger on the downstream FILTER
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        b = id_map[node_id]         # downstream FILTER (keep this id)
        a = id_map[b.input]         # upstream FILTER (remove)

        merged = FilterNode(
            id=b.id,
            input=a.input,
            where={"fn": "and", "args": [a.where, b.where]},
            tune=b.tune,
        )

        new_nodes = [merged if n.id == b.id else n
                     for n in plan.nodes if n.id != a.id]
        new_output = b.id if plan.output == a.id else plan.output
        return Plan(version=plan.version, nodes=new_nodes, output=new_output)
