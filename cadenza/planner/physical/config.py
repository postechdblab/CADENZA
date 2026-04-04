"""
planner/physical/config.py
────────────────────────────────────────
PhysicalConfig — tuning knobs for the Physical Planner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Tuple

from cadenza.adapters.protocol import LLMAdapter


@dataclass
class PhysicalConfig:
    # ── Bayesian Optimisation ─────────────────────────────────────────────────
    bo_n_trials: int = 5
    w_quality: float = 1.0
    w_cost: float = 0.4
    w_latency: float = 0.3
    objective_term: Literal["scalar", "pareto_hv"] = "scalar"
    hv_reference: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ── Router synthesis ──────────────────────────────────────────────────────
    router_strategy: Literal["generative", "random"] = "generative"
    planning_lm: Optional[LLMAdapter] = None

    # ── Symbolic stage ───────────────────────────────────────────────────────
    enable_symbolic: bool = False

    # ── Execution ─────────────────────────────────────────────────────────────
    max_workers: int = 16
    # (result_df: pd.DataFrame, gt_df: pd.DataFrame) -> float
    quality_evaluator: Optional[Callable] = None
