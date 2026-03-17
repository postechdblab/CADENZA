"""
planner/logical/rules/decompose.py
────────────────────────────────────────
DecomposableExtractionRule — insert FLAT_MAP(split_fixed) before a CATALOG
operator that is marked decomposable=True.

  BEFORE:  ... → nA(CATALOG, decomposable=True, bind={slot: col})
  AFTER:   ... → nX(FLAT_MAP split_fixed col → "chunk")
              → nA(CATALOG, bind={slot: "chunk"})

The rule:
  1. Identifies the primary input column (first bind value, or "text" as fallback).
  2. Inserts a FLAT_MAP node immediately upstream of the CATALOG in the node list.
  3. Updates the CATALOG's input pointer and rebinds the primary slot to "chunk".

chunk_size defaults to 512 characters (override via constructor).
This is a semantic (approximate) rule — marked is_exact = False.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from cadenza.common.logical import FlatMapEmitFn, FlatMapNode, Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog

_CHUNK_COL = "chunk"


class DecomposableExtractionRule(TransformRule):
    """Insert FLAT_MAP(split_fixed) before decomposable CATALOG operators."""

    is_exact = False

    def __init__(self, chunk_size: int = 512) -> None:
        self._chunk_size = chunk_size

    def applicable_nodes(self, plan, oracle, catalog):
        result = []
        for node in plan.nodes:
            if node.op != "CATALOG":
                continue
            logical_op = catalog.logical_ops.get(node.name)
            if logical_op is not None and logical_op.decomposable:
                result.append(node.id)
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        nc = id_map[node_id]   # CATALOG node

        # Primary column: first bind value, fallback to "text"
        primary_col = next(iter(nc.bind.values()), "text") if nc.bind else "text"
        flat_id = f"{nc.id}_flat"

        emit = FlatMapEmitFn(
            fn="split_fixed",
            args=[primary_col, {"lit": self._chunk_size}, {"lit": 0}],
            **{"as": _CHUNK_COL},
        )
        new_flat = FlatMapNode(id=flat_id, input=nc.input, emit=emit)

        # Rebind primary slot → chunk col; other slots unchanged
        new_bind = {
            slot: (_CHUNK_COL if col == primary_col else col)
            for slot, col in nc.bind.items()
        }
        new_catalog = nc.model_copy(update={"input": flat_id, "bind": new_bind})

        # Insert FLAT_MAP before CATALOG in node list
        new_nodes: List = []
        for n in plan.nodes:
            if n.id == nc.id:
                new_nodes.append(new_flat)
                new_nodes.append(new_catalog)
            else:
                new_nodes.append(n)

        return Plan(version=plan.version, nodes=new_nodes, output=plan.output)
