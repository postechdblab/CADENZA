"""
planner/logical/rules/commutative.py
──────────────────────────────────────────
CommutativeReorderingRule — reorders adjacent CATALOG operators when safe.

Two adjacent per-tuple Apply operators (CATALOG nodes) can be swapped when
neither reads attributes produced by the other:
    Free(Op1) ∩ Attr(Op2) = ∅  AND  Free(Op2) ∩ Attr(Op1) = ∅

This is an exact structural rule (preserves denotation).

Currently disabled by default — included for completeness with the paper's
rule set but not added to DEFAULT_RULES.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


class CommutativeReorderingRule(TransformRule):
    """Swap two adjacent CATALOG nodes when their attributes are independent."""

    is_exact = True

    def applicable_nodes(
        self,
        plan: Plan,
        oracle: ColumnOracle,
        catalog: "CadenzaCatalog",
    ) -> List[str]:
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op != "CATALOG":
                continue
            upstream = id_map.get(getattr(node, "input", None))
            if upstream is None or upstream.op != "CATALOG":
                continue

            # Attr(upstream) = output columns produced by upstream CATALOG
            up_logical = catalog.logical_ops.get(upstream.name)
            if up_logical is None:
                continue
            up_prefix = upstream.output_prefix or ""
            up_attrs = {f"{up_prefix}{c.name}" for c in up_logical.outputs}

            # Attr(node) = output columns produced by this CATALOG
            node_logical = catalog.logical_ops.get(node.name)
            if node_logical is None:
                continue
            node_prefix = node.output_prefix or ""
            node_attrs = {f"{node_prefix}{c.name}" for c in node_logical.outputs}

            # Free(node) = columns read by node's params (column refs only)
            node_resolved = node.resolved_params()
            node_free = {
                v["col"] for v in node_resolved.values()
                if isinstance(v, dict) and "col" in v
            } or set(node.bind.values())
            # Free(upstream) = columns read by upstream's params (column refs only)
            up_resolved = upstream.resolved_params()
            up_free = {
                v["col"] for v in up_resolved.values()
                if isinstance(v, dict) and "col" in v
            } or set(upstream.bind.values())

            # Commutative condition:
            # Free(node) ∩ Attr(upstream) = ∅ AND Free(upstream) ∩ Attr(node) = ∅
            if not node_free.intersection(up_attrs) and not up_free.intersection(node_attrs):
                result.append(node.id)
        return result

    def apply(
        self,
        plan: Plan,
        node_id: str,
        catalog: "CadenzaCatalog",
        oracle: ColumnOracle,
    ) -> Plan:
        id_map = plan.to_id_map()
        b = id_map[node_id]     # downstream CATALOG
        a = id_map[b.input]     # upstream CATALOG

        # ID-swap: a's id → b's operator, b's id → a's operator
        new_a = b.model_copy(update={"id": a.id, "input": a.input})
        new_b = a.model_copy(update={"id": b.id, "input": a.id})

        new_nodes = [
            new_a if n.id == a.id else new_b if n.id == b.id else n
            for n in plan.nodes
        ]
        return Plan(version=plan.version, nodes=new_nodes, output=plan.output)
