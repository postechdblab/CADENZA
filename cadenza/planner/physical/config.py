"""
planner/physical/config.py
────────────────────────────────────────
PhysicalConfig — tuning knobs for the Physical Planner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Tuple

from cadenza.adapters.protocol import LLMAdapter

_PROFILES = {
    "quality":  (1.0, 0.1, 0.1),
    "balanced": (1.0, 0.4, 0.3),
    "cost":     (0.6, 1.0, 0.3),
    "fast":     (0.6, 0.2, 1.0),
}


@dataclass
class PhysicalConfig:
    # ── Optimization profile ─────────────────────────────────────────────────
    optimize_for: Literal["quality", "balanced", "cost", "fast"] = "balanced"
    w_quality: Optional[float] = None   # override profile weight
    w_cost: Optional[float] = None      # override profile weight
    w_latency: Optional[float] = None   # override profile weight

    # ── Bayesian Optimisation ────────────────────────────────────────────────
    bo_n_trials: int = 5
    objective_term: Literal["scalar", "pareto_hv"] = "scalar"
    hv_reference: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ── Router synthesis ─────────────────────────────────────────────────────
    router_strategy: Literal["generative", "random"] = "generative"
    planning_lm: Optional[LLMAdapter] = None

    # ── Execution ────────────────────────────────────────────────────────────
    max_workers: int = 16
    # (result_df: pd.DataFrame, gt_df: pd.DataFrame) -> float
    quality_evaluator: Optional[Callable] = None

    def effective_weights(self) -> Tuple[float, float, float]:
        """Return (w_quality, w_cost, w_latency) resolved from profile + overrides."""
        pq, pc, pl = _PROFILES[self.optimize_for]
        return (
            self.w_quality if self.w_quality is not None else pq,
            self.w_cost if self.w_cost is not None else pc,
            self.w_latency if self.w_latency is not None else pl,
        )
