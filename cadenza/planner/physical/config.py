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
    "quality":    (1.0, 0.1, 0.1),
    "balanced":   (1.0, 0.4, 0.3),
    "efficiency": (0.3, 1.0, 1.0),
}


@dataclass
class PhysicalConfig:
    # ── Optimization profile ─────────────────────────────────────────────────
    optimize_for: Literal["quality", "balanced", "efficiency"] = "balanced"
    w_quality: Optional[float] = None   # override profile weight
    w_cost: Optional[float] = None      # override profile weight
    w_latency: Optional[float] = None   # override profile weight

    # ── Bayesian Optimisation ────────────────────────────────────────────────
    bo_n_trials: int = 5
    objective_term: Literal["scalar", "pareto_hv", "constrained"] = "scalar"
    # Tuner sampler for the scalar objective (ablation experiment 1: BO vs
    # baselines under an identical trial budget / search space).
    #   bo     → BoTorch GP + q-Expected Improvement (default)
    #   random → uniform random search
    #   sobol  → scrambled Sobol' quasi-random sequence
    #   grid   → coarse grid over the most influential dims (rest random)
    bo_sampler: Literal["bo", "random", "sobol", "grid"] = "bo"
    # Sampler RNG seed — vary across repeats to get mean±std convergence curves.
    bo_seed: int = 42
    # Routing parameterization (ablation experiment 2): how cascade-router
    # scores map to stage cutpoints. pct_softmax is the paper default.
    param_encoding: Literal[
        "pct_softmax", "pct_ordered", "raw_softmax", "raw_ordered"
    ] = "pct_softmax"
    hv_reference: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # ── Constrained mode ─────────────────────────────────────────────────────
    # Hard limits expressed in **full-data** units (seconds, USD). BO evaluates
    # each trial on the validation sample and extrapolates to full data via
    # join-aware M/N scaling, then feeds the violation to Optuna as a native
    # constraint (BoTorch feasibility-weighted acquisition); selection is
    # feasibility-first, falling back to the closest-to-feasible trial.
    #
    # Setting either field auto-promotes objective_term to "constrained" inside
    # the optimizer. Leave both None for the standard weighted-utility loop.
    latency_max: Optional[float] = None
    cost_max: Optional[float] = None

    # LLM concurrency assumed when extrapolating LLM latency to full data.
    # latency_llm_full ≈ estimated_llm_latency_sample * (M/N) / concurrency_factor
    concurrency_factor: float = 1.0

    # Multiplier applied to the extrapolated **latency** before comparing to
    # the user limit — guards against under-estimation on small samples. Cost
    # is deterministic (token×rate) so no margin is applied to it.
    safety_margin: float = 1.2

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
