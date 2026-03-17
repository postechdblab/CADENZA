"""
planner/logical/rules/filter_pushdown.py
─────────────────────────────────────────────
Three filter-pushdown structural rules:

  FilterPushdownCatalogRule  — push FILTER below CATALOG
  FilterPushdownMapRule      — push FILTER below MAP
  FilterPushdownJoinRule     — push FILTER below JOIN (one-side predicate)

All are exact (safe to apply whenever the dependency condition holds).

Rewrite strategy: ID-swap.
  Given upstream node A (e.g. CATALOG) → downstream node B (e.g. FILTER),
  the new plan assigns:
    • A's old id  → the FILTER node  (reads from A's old upstream)
    • B's old id  → the CATALOG node (reads from the FILTER)
  All downstream references to B's id remain valid and now point at the
  CATALOG output, which is correct (FILTER doesn't change schema).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from cadenza.common.logical import FilterNode, Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule, extract_col_refs

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


def _replace_nodes(plan: Plan, replacements: dict) -> Plan:
    """Return a new Plan with nodes replaced by id. replacements = {id: new_node}."""
    new_nodes = [replacements.get(n.id, n) for n in plan.nodes]
    return Plan(version=plan.version, nodes=new_nodes, output=plan.output)


class FilterPushdownCatalogRule(TransformRule):
    """Push FILTER below CATALOG when Free(FILTER) ∩ Attr(CATALOG) = ∅."""

    is_exact = True

    def applicable_nodes(self, plan, oracle, catalog):
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op != "FILTER":
                continue
            upstream = id_map.get(node.input)
            if upstream is None or upstream.op != "CATALOG":
                continue
            logical_op = catalog.logical_ops.get(upstream.name)
            if logical_op is None:
                continue
            prefix = upstream.output_prefix or ""
            catalog_attrs = {f"{prefix}{c.name}" for c in logical_op.outputs}
            if not extract_col_refs(node.where).intersection(catalog_attrs):
                result.append(node.id)
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        b = id_map[node_id]     # FILTER (downstream)
        a = id_map[b.input]     # CATALOG (upstream)
        # ID-swap: a's id → new FILTER, b's id → new CATALOG
        new_filter = FilterNode(id=a.id, input=a.input, where=b.where, tune=b.tune)
        new_catalog = a.model_copy(update={"id": b.id, "input": a.id})
        return _replace_nodes(plan, {a.id: new_filter, b.id: new_catalog})


class FilterPushdownMapRule(TransformRule):
    """Push FILTER below MAP when Free(FILTER) ∩ Attr(MAP) = ∅."""

    is_exact = True

    def applicable_nodes(self, plan, oracle, catalog):
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op != "FILTER":
                continue
            upstream = id_map.get(node.input)
            if upstream is None or upstream.op != "MAP":
                continue
            map_attrs = set(upstream.adds.keys())
            if not extract_col_refs(node.where).intersection(map_attrs):
                result.append(node.id)
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        b = id_map[node_id]     # FILTER (downstream)
        a = id_map[b.input]     # MAP (upstream)
        new_filter = FilterNode(id=a.id, input=a.input, where=b.where, tune=b.tune)
        new_map = a.model_copy(update={"id": b.id, "input": a.id})
        return _replace_nodes(plan, {a.id: new_filter, b.id: new_map})


class FilterPushdownJoinRule(TransformRule):
    """Push FILTER below JOIN when Free(FILTER) ⊆ one join-input's schema.

    Safe sides per join type:
      INNER      — both sides
      LEFT JOIN  — left side only  (right-side nulls make right filters unsafe)
      RIGHT JOIN — right side only
      FULL JOIN  — neither side    (both sides can produce nulls)
    Also applies to SEMI_JOIN and ANTI_JOIN (treated like INNER for left side).
    """

    is_exact = True

    def applicable_nodes(self, plan, oracle, catalog):
        id_map = plan.to_id_map()
        result = []
        for node in plan.nodes:
            if node.op != "FILTER":
                continue
            upstream = id_map.get(node.input)
            if upstream is None or upstream.op not in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
                continue
            refs = extract_col_refs(node.where)
            left_schema = set(oracle.columns_before(upstream.id))
            right_schema = set(oracle.right_columns_before(upstream.id))
            how = getattr(upstream, "how", "INNER")
            can_left = refs.issubset(left_schema) and how in {"INNER", "LEFT", "SEMI_JOIN", "ANTI_JOIN"}
            can_right = refs.issubset(right_schema) and how in {"INNER", "RIGHT"}
            if can_left or can_right:
                result.append(node.id)
        return result

    def apply(self, plan, node_id, catalog, oracle):
        id_map = plan.to_id_map()
        nf = id_map[node_id]       # FILTER (downstream of JOIN)
        nj = id_map[nf.input]      # JOIN
        refs = extract_col_refs(nf.where)
        left_schema = set(oracle.columns_before(nj.id))
        push_left = refs.issubset(left_schema)

        if push_left:
            target_input = nj.left
            new_filter = FilterNode(id=nj.id, input=target_input,
                                    where=nf.where, tune=nf.tune)
            new_join = nj.model_copy(update={"id": nf.id, "left": nj.id})
        else:
            target_input = nj.right
            new_filter = FilterNode(id=nj.id, input=target_input,
                                    where=nf.where, tune=nf.tune)
            new_join = nj.model_copy(update={"id": nf.id, "right": nj.id})

        return _replace_nodes(plan, {nj.id: new_filter, nf.id: new_join})
