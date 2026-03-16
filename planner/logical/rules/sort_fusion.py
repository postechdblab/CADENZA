"""
planner/logical/rules/sort_fusion.py
──────────────────────────────────────────
SortLimitFusionRule — eliminate redundant SORT nodes adjacent to TOPK/LIMIT.

Two sub-patterns, both triggered on the downstream node:

  5a  SORT(by=X) → LIMIT(n=K)           ==>  TOPK(by=X, k=K)
      (LLM often generates SORT+LIMIT instead of TOPK)

  5b  SORT(by=X) → TOPK(by=X, k=K)     ==>  TOPK(by=X, k=K)
      (SORT is redundant; TOPK already sorts internally)
      Only fires when the SORT key list is identical to the TOPK key list.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from cadenza.common.logical import Plan, TopKNode
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


def _same_sort_keys(sort_by, topk_by) -> bool:
    if len(sort_by) != len(topk_by):
        return False
    return all(s.key == t.key and s.order == t.order
               for s, t in zip(sort_by, topk_by))


class SortLimitFusionRule(TransformRule):
    """Fuse SORT+LIMIT → TOPK, and drop SORT before TOPK with same keys."""

    is_exact = True

    def applicable_nodes(self, plan, oracle, catalog):
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op == "LIMIT":
                upstream = id_map.get(node.input)
                if upstream is not None and upstream.op == "SORT":
                    result.append(node.id)     # 5a trigger: LIMIT node
            elif node.op == "TOPK":
                upstream = id_map.get(node.input)
                if (upstream is not None and upstream.op == "SORT"
                        and _same_sort_keys(upstream.by, node.by)):
                    result.append(node.id)     # 5b trigger: TOPK node
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        node = id_map[node_id]
        sort_node = id_map[node.input]   # upstream SORT

        if node.op == "LIMIT":
            # 5a: replace SORT+LIMIT with a single TOPK (keep LIMIT's id)
            new_topk = TopKNode(
                id=node.id,
                input=sort_node.input,
                by=sort_node.by,
                k=node.n,
            )
            new_nodes = [new_topk if n.id == node.id else n
                         for n in plan.nodes if n.id != sort_node.id]
        else:
            # 5b: remove SORT, update TOPK's input (keep TOPK's id)
            new_topk = node.model_copy(update={"input": sort_node.input})
            new_nodes = [new_topk if n.id == node.id else n
                         for n in plan.nodes if n.id != sort_node.id]

        new_output = node.id if plan.output == sort_node.id else plan.output
        return Plan(version=plan.version, nodes=new_nodes, output=new_output)
