"""
common/physical.py
───────────────────────────────
Physical-plan helpers.

Physical-plan helpers.

Assembles execution parameters from a CatalogNode.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from cadenza.common.logical import CatalogNode, Plan


@dataclass
class PhysicalPlan:
    """A compiled, executable physical plan.

    Attributes:
        plan        : Logical Plan with all TuneSpec.value fields populated.
        router_fns  : Per-node router callables injected at execution time.
                      Key = node_id, value = Callable[[pd.DataFrame], np.ndarray].
                      Only present for CATALOG nodes that need data-aware routing.
        output      : Output node id (mirrors plan.output).
    """
    plan: Plan
    router_fns: Dict[str, Callable] = field(default_factory=dict)
    output: str = ""

    def __post_init__(self) -> None:
        if not self.output:
            self.output = self.plan.output


def build_catalog_params(
    node: CatalogNode,
    literal_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge literal params and tune.effective() from a CatalogNode into a flat dict.

    This dict is passed as the params argument to operator.execute(df, params, rm).

    Args:
        node: CatalogNode with tune specs.
        literal_params: Pre-extracted literal params from unified params resolution.
    """
    params: Dict[str, Any] = {}

    # 1. user/LLM-provided semantic parameters (literals only)
    params.update(literal_params or {})

    # 2. BO-tunable parameters (effective value or default)
    for key, spec in node.tune.items():
        if key in params:
            raise ValueError(
                f"[build_catalog_params] Key conflict between params and tune: {key!r} "
                f"(node_id={node.id!r})"
            )
        params[key] = spec.effective()

    # 3. metadata
    params["__node_id__"] = node.id
    params["__op_name__"] = node.name

    return params
