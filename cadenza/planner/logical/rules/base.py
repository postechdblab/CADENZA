"""
planner/logical/rules/base.py
──────────────────────────────────
TransformRule ABC + extract_col_refs() helper.

extract_col_refs(predicate) strips string literals and returns all identifier
tokens that are not expression keywords — these are the column names the
predicate "reads" (Free variables).
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, List

from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


# Keywords that appear in predicate strings but are NOT column names
_EXPR_KEYWORDS = frozenset({
    "and", "or", "not", "in", "is", "true", "false", "null", "none",
    "contains", "not_contains", "isin", "not_isin",
    "startswith", "endswith", "len", "lower", "upper", "strip",
    "abs", "round", "if_else", "to_str", "to_int", "to_float",
    "slice", "concat",
})


def _extract_col_refs_from_tree(expr) -> set:
    """Recursively extract column names from an expression tree."""
    if isinstance(expr, dict):
        if "col" in expr and len(expr) == 1:
            return {expr["col"]}
        if "fn" in expr:
            cols = set()
            for arg in expr.get("args", []):
                cols |= _extract_col_refs_from_tree(arg)
            return cols
    return set()


def extract_col_refs(predicate) -> set:
    """Return the set of column names referenced in a predicate.

    Supports both expression tree (dict) and legacy string format.
    """
    # Expression tree
    if isinstance(predicate, dict):
        return _extract_col_refs_from_tree(predicate)

    if not isinstance(predicate, str):
        return set()

    # Legacy string path
    cleaned = re.sub(r"'[^']*'", " ", predicate)
    cleaned = re.sub(r'"[^"]*"', " ", cleaned)
    cleaned = re.sub(r"\b\d+(\.\d+)?\b", " ", cleaned)
    tokens = re.findall(r"\b[a-zA-Z_]\w*\b", cleaned)
    return {t for t in tokens if t.lower() not in _EXPR_KEYWORDS}


class TransformRule(ABC):
    """Base class for plan transformation rules.

    is_exact = True  → structural rule; always safe; applied in-place by
                       RuleEnumerator until no more rules fire.
    is_exact = False → semantic rule; introduces a candidate alternative plan.
    """

    is_exact: bool

    @abstractmethod
    def applicable_nodes(
        self,
        plan: Plan,
        oracle: ColumnOracle,
        catalog: "CadenzaCatalog",
    ) -> List[str]:
        """Return the node_ids at which this rule can fire."""
        ...

    @abstractmethod
    def apply(
        self,
        plan: Plan,
        node_id: str,
        catalog: "CadenzaCatalog",
        oracle: ColumnOracle,
    ) -> Plan:
        """Return a new Plan with the rule applied at node_id."""
        ...
