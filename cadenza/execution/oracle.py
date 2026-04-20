"""
execution/oracle.py
────────────────────────────────
ColumnOracle — tracks which columns are available after each node executes.

Used by:
  - PlanValidator stage 3 (M10): column reference validation before execution
  - PromptBuilder (M10): generates per-node available column lists for the LLM

The schema logic here mirrors the engine's execution behaviour in engine.py.
When engine.py changes how a node modifies the schema, this file must be updated
in the same commit.

Exported:
    schema_after(node, input_schema, catalog, table_schemas) -> List[str]
    build_lineage(plan, table_schemas, catalog) -> Dict[str, List[str]]
    ColumnOracle  — stateful wrapper for repeated column lookups
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from cadenza.common.logical import Plan


def schema_after(
    node: Any,
    input_schema: List[str],
    catalog: Any,
    table_schemas: Dict[str, List[str]],
) -> List[str]:
    """Compute the output column schema for one node.

    Args:
        node          : any LogicalNode (from common/logical.py)
        input_schema  : columns available as input to this node
                        (for JOIN, pass the merged left+right schema)
        catalog       : CadenzaCatalog (needed for CATALOG nodes)
        table_schemas : dict of table_name → column_list (needed for SCAN)

    Returns:
        List of column names available after this node executes.
    """
    op = node.op

    if op == "SCAN":
        return list(table_schemas.get(node.table, []))

    if op == "PROJECT":
        renamed = node.rename or {}
        return [renamed.get(c, c) for c in node.keep]

    if op in {"FILTER", "DISTINCT", "SORT", "TOPK", "LIMIT"}:
        return list(input_schema)

    if op == "MAP":
        existing = set(input_schema)
        new_cols = [c for c in node.adds if c not in existing]
        return list(input_schema) + new_cols

    if op == "FLAT_MAP":
        emit = node.emit
        if hasattr(emit, "from_"):
            # FlatMapEmitFrom: replace the source list-column with the emit alias
            src = emit.from_
            alias = emit.as_
            cols = [alias if c == src else c for c in input_schema]
            if alias not in input_schema:
                cols = [c for c in input_schema if c != src] + [alias]
            return cols
        if hasattr(emit, "as_"):
            # FlatMapEmitFn: adds one new column
            alias = emit.as_
            if alias in input_schema:
                return list(input_schema)
            return list(input_schema) + [alias]
        return list(input_schema)

    if op in {"SEMI_JOIN", "ANTI_JOIN"}:
        # Always returns left-only schema — right columns never added
        return list(input_schema)

    if op == "JOIN":
        # input_schema is the merged left+right schema computed by build_lineage
        # (already accounts for engine's pandas merge suffix behavior).
        return list(input_schema)

    if op == "REDUCE":
        measure_cols: List[str] = []
        for m in node.measures:
            if m.agg == "PICK_BEST":
                prefix = m.output_prefix or ""
                for c in (m.take or []):
                    measure_cols.append(f"{prefix}{c}")
            else:
                measure_cols.append(m.output)
        return list(node.group_by) + measure_cols

    if op == "UNION":
        return list(node.schema_cols)

    if op == "CATALOG":
        logical_op = catalog.logical_ops.get(node.name) if catalog else None
        if logical_op is None:
            return list(input_schema)  # unknown op — preserve input conservatively
        new_cols = [c.name for c in logical_op.outputs]
        if node.output_prefix:
            new_cols = [f"{node.output_prefix}{c}" for c in new_cols]
        return list(input_schema) + new_cols

    # Unknown op — return input unchanged
    return list(input_schema)


def build_lineage(
    plan: Plan,
    table_schemas: Dict[str, List[str]],
    catalog: Any,
) -> Dict[str, List[str]]:
    """Build column lineage for every node in the plan.

    Returns:
        {node_id: List[str]} — columns available AFTER each node executes,
        computed in topological order.
    """
    id_map = plan.to_id_map()
    lineage: Dict[str, List[str]] = {}

    for node_id in plan.topo():
        node = id_map[node_id]
        op = node.op

        # Resolve input_schema for this node
        if op == "SCAN":
            input_schema: List[str] = []

        elif op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
            left_schema = lineage.get(node.left, [])
            right_schema = lineage.get(node.right, [])
            if op == "JOIN":
                # Mirror the engine's pandas merge behavior (engine.py JOIN):
                # join keys with identical names on both sides collapse to a
                # single output column; any other name that exists on both
                # sides gets the configured suffixes (default "_x"/"_y").
                suffixes = getattr(node, "suffixes", None) or {}
                if isinstance(suffixes, dict):
                    left_sfx = suffixes.get("left", "_x")
                    right_sfx = suffixes.get("right", "_y")
                else:  # pragma: no cover — defensive
                    left_sfx, right_sfx = "_x", "_y"

                left_keys = {c.left for c in getattr(node, "on", [])}
                right_keys = {c.right for c in getattr(node, "on", [])}
                # Keys collapse when left_on[i] has the same name as right_on[i]
                collapsed_keys = {
                    c.left for c in getattr(node, "on", []) if c.left == c.right
                }

                left_set = set(left_schema)
                right_set = set(right_schema)
                overlap = left_set & right_set

                merged: List[str] = []
                for c in left_schema:
                    if c in overlap and c not in collapsed_keys:
                        merged.append(f"{c}{left_sfx}")
                    else:
                        merged.append(c)
                for c in right_schema:
                    if c in collapsed_keys:
                        # already represented by left side
                        continue
                    if c in overlap:
                        merged.append(f"{c}{right_sfx}")
                    else:
                        merged.append(c)
                input_schema = merged
            else:
                # SEMI/ANTI: only left columns flow in
                input_schema = list(left_schema)

        elif op == "UNION":
            input_schema = []  # UNION defines its own schema via schema_cols

        else:
            upstream_id = getattr(node, "input", None)
            input_schema = list(lineage.get(upstream_id, [])) if upstream_id else []

        lineage[node_id] = schema_after(node, input_schema, catalog, table_schemas)

    return lineage


class ColumnOracle:
    """Stateful wrapper around build_lineage for repeated column lookups.

    Build once per plan; query many times without re-computing lineage.

    Usage:
        oracle = ColumnOracle(plan, table_schemas, catalog)
        cols = oracle.columns_after("n2")   # columns in output of node n2
        cols = oracle.columns_before("n3")  # columns available as input to n3
    """

    def __init__(
        self,
        plan: Plan,
        table_schemas: Dict[str, List[str]],
        catalog: Any,
    ) -> None:
        self._plan = plan
        self._id_map = plan.to_id_map()
        self._lineage = build_lineage(plan, table_schemas, catalog)

    def columns_after(self, node_id: str) -> List[str]:
        """Columns in the output DataFrame of node_id."""
        return list(self._lineage.get(node_id, []))

    def columns_before(self, node_id: str) -> List[str]:
        """Columns available as input to node_id (from its primary upstream node).

        For JOIN/SEMI_JOIN/ANTI_JOIN, returns the LEFT input schema.
        For UNION, returns [] (UNION has no single input).
        """
        node = self._id_map.get(node_id)
        if node is None:
            return []
        op = node.op
        if op == "SCAN":
            return []
        if op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
            return list(self._lineage.get(node.left, []))
        if op == "UNION":
            return []
        upstream_id = getattr(node, "input", None)
        if upstream_id is None:
            return []
        return list(self._lineage.get(upstream_id, []))

    def right_columns_before(self, node_id: str) -> List[str]:
        """For JOIN/SEMI_JOIN/ANTI_JOIN: returns the RIGHT input schema.

        Returns [] for all other node types.
        """
        node = self._id_map.get(node_id)
        if node is None or node.op not in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
            return []
        return list(self._lineage.get(node.right, []))

    def all_lineage(self) -> Dict[str, List[str]]:
        """Full lineage dict for inspection or serialization."""
        return dict(self._lineage)
