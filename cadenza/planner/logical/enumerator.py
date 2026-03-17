"""
planner/logical/enumerator.py
───────────────────────────────────
RuleEnumerator — applies TransformRules to generate candidate plans.

Algorithm:
  1. Apply exact (structural) rules exhaustively on the base plan,
     iterating until no rule fires.  This produces a single optimised plan.
  2. Apply each approximate (semantic) rule to the optimised plan to
     generate additional candidate plans.
  3. Return [optimised_plan, *approximate_variants].
     The original (pre-optimisation) plan is NOT returned separately unless
     no exact rule fired (in which case the optimised plan IS the original).

Exported:
    DEFAULT_RULES   — the standard rule set
    RuleEnumerator
"""
from __future__ import annotations

from typing import Dict, List, Optional

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules import (
    CrossModalProxyRule,
    DecomposableExtractionRule,
    FilterFusionRule,
    FilterPushdownCatalogRule,
    FilterPushdownJoinRule,
    FilterPushdownMapRule,
    SortLimitFusionRule,
    TransformRule,
)

DEFAULT_RULES: List[TransformRule] = [
    FilterPushdownCatalogRule(),
    FilterPushdownMapRule(),
    FilterFusionRule(),
    FilterPushdownJoinRule(),
    SortLimitFusionRule(),
    DecomposableExtractionRule(),
    CrossModalProxyRule(),
]


class RuleEnumerator:
    """Generates candidate plans by applying transformation rules.

    Args:
        catalog : CadenzaCatalog — needed to check CATALOG node specs.
        rules   : List of TransformRule instances.  Defaults to DEFAULT_RULES.
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        rules: Optional[List[TransformRule]] = None,
    ) -> None:
        self._catalog = catalog
        self._rules = rules if rules is not None else list(DEFAULT_RULES)

    def enumerate(
        self,
        plan: Plan,
        table_schemas: Dict[str, List[str]],
    ) -> List[Plan]:
        """Apply rules and return all candidate plans.

        The first element is always the structurally-optimised plan (exact
        rules applied until fixed-point).  Subsequent elements are semantic
        variants (one per applicable approximate rule × applicable node).

        Returns [original] if no rules apply at all.
        """
        current = self._apply_exact(plan, table_schemas)
        results = [current]
        results.extend(self._apply_approximate(current, table_schemas))
        return results

    # ── Private ───────────────────────────────────────────────────────────────

    def _apply_exact(self, plan: Plan, table_schemas: dict) -> Plan:
        """Exhaust all exact rules (fixed-point iteration)."""
        current = plan
        while True:
            oracle = ColumnOracle(current, table_schemas, self._catalog)
            fired = False
            for rule in self._rules:
                if not rule.is_exact:
                    continue
                nodes = rule.applicable_nodes(current, oracle, self._catalog)
                if nodes:
                    current = rule.apply(current, nodes[0], self._catalog, oracle)
                    fired = True
                    break   # restart with fresh oracle after each rewrite
            if not fired:
                break
        return current

    def _apply_approximate(self, plan: Plan, table_schemas: dict) -> List[Plan]:
        """Generate one candidate per (approximate rule, applicable node)."""
        oracle = ColumnOracle(plan, table_schemas, self._catalog)
        variants: List[Plan] = []
        for rule in self._rules:
            if rule.is_exact:
                continue
            for node_id in rule.applicable_nodes(plan, oracle, self._catalog):
                variants.append(rule.apply(plan, node_id, self._catalog, oracle))
        return variants
