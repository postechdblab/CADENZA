"""
planner/physical/physical_planner.py
──────────────────────────────────────────────────
PhysicalPlanner — orchestrates compilation and optimization of candidate Plans.

Flow:
  1. PhysicalPlanCompiler.compile_plans(candidates) → List[PhysicalPlan]
  2. For each PhysicalPlan: PhysicalPlanOptimizer.optimize(pp, val_df, gt_df)
  3. Return the PhysicalPlan with the highest weighted utility score.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.common.physical import PhysicalPlan
from cadenza.execution.engine import CadenzaEngine
from cadenza.planner.physical.compiler import PhysicalPlanCompiler
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.optimizer import PhysicalPlanOptimizer

logger = logging.getLogger(__name__)

# In-process cache of compiled physical plans keyed by instruction, used only
# when CADENZA_FREEZE_PLANS is set (ablation experiments). Lets a single-process
# sweep reuse one fixed candidate-plan set across samplers/seeds. Clear with
# clear_frozen_plans().
_FROZEN_PLANS: Dict[str, List] = {}


def clear_frozen_plans() -> None:
    """Drop the in-process frozen-plan cache (call between queries)."""
    _FROZEN_PLANS.clear()


class PhysicalPlanner:
    """End-to-end physical planner: compile + optimize candidate logical plans.

    Usage::

        planner = PhysicalPlanner(catalog, config=config, engine=engine, rm=rm)
        best_pp = planner.plan(
            candidates=[plan_a, plan_b],
            validation_data=val_df,
            ground_truth_data=gt_df,
        )
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        config: Optional[PhysicalConfig] = None,
        engine: Optional[CadenzaEngine] = None,
        rm: Any = None,
    ) -> None:
        self.catalog = catalog
        self.config = config or PhysicalConfig()
        self.rm = rm

        self._executor = ThreadPoolExecutor(max_workers=self.config.max_workers)

        if engine is None:
            engine = CadenzaEngine(catalog, rm=rm)
        self.engine = engine

        self.compiler = PhysicalPlanCompiler(
            config=self.config,
            catalog=self.catalog,
            executor=self._executor,
        )
        self.optimizer = PhysicalPlanOptimizer(
            config=self.config,
            engine=self.engine,
            rm=self.rm,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def plan(
        self,
        candidates: List[Plan],
        validation_data: pd.DataFrame,
        ground_truth_data: pd.DataFrame,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> PhysicalPlan:
        """Select the best physical plan from a list of logical candidate plans.

        Args:
            candidates       : Logical Plans from RuleEnumerator (or a single plan).
            validation_data  : Small representative sample used for BO evaluation.
            ground_truth_data: Ground-truth labels matched to validation_data.
            tables           : Additional table name → DataFrame mappings for SCAN nodes
                               that are not covered by validation_data.

        Returns:
            The PhysicalPlan with the highest weighted utility after BO.
        """
        if not candidates:
            raise ValueError("candidates must be non-empty.")

        # Plan-freeze (ablation experiments): when CADENZA_FREEZE_PLANS is set,
        # compile the candidate plans (logical→physical incl. generative router
        # synthesis) ONCE per instruction and reuse the compiled set across
        # later runs. This (a) fixes the candidate plans so a BO-vs-baseline
        # sampler comparison is apples-to-apples, and (b) skips the expensive
        # router synthesis on every repeat. No-op (default) when unset.
        import os as _os
        _freeze = bool(_os.environ.get("CADENZA_FREEZE_PLANS"))
        # Freeze key defaults to the (enriched) instruction, but can be pinned
        # via CADENZA_FREEZE_KEY so plans are reused even when the instruction
        # varies run-to-run (e.g. exp-4 resamples the validation set, which
        # changes the few-shot-enriched instruction but should NOT re-synthesize
        # the candidate plans).
        _key = (
            (_os.environ.get("CADENZA_FREEZE_KEY")
             or getattr(self.compiler, "instruction", "") or "")
            if _freeze else ""
        )
        if _key and _key in _FROZEN_PLANS:
            physical_plans = _FROZEN_PLANS[_key]
            logger.info(
                "[PhysicalPlanner] Reusing %d FROZEN physical plan(s).",
                len(physical_plans),
            )
        else:
            logger.info(
                "[PhysicalPlanner] Compiling %d candidate plan(s)...",
                len(candidates),
            )
            physical_plans = self.compiler.compile_plans(candidates)
            if not physical_plans:
                raise RuntimeError(
                    "PhysicalPlanCompiler returned no plans. "
                    "Check that all CATALOG nodes have registered physical operators."
                )
            if _key:
                _FROZEN_PLANS[_key] = physical_plans
        self.last_physical_plans = physical_plans

        logger.info(
            "[PhysicalPlanner] Optimizing %d physical plan(s)...", len(physical_plans)
        )

        self.last_plan_results: List[Dict] = []

        constrained_mode = (
            getattr(self.config, "latency_max", None) is not None
            or getattr(self.config, "cost_max", None) is not None
            or getattr(self.config, "objective_term", "scalar") == "constrained"
        )

        for i, pp in enumerate(physical_plans):
            ops = " → ".join(
                f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
                for n in pp.plan.nodes
            )
            logger.info(
                "[PhysicalPlanner] Plan %d/%d: %s",
                i + 1, len(physical_plans), ops,
            )
            try:
                result = self.optimizer.optimize(
                    pp, validation_data, ground_truth_data, tables=tables
                )
            except Exception as e:
                # A plan that blows up during optimisation (e.g. an
                # incompatible sampler/param combo) gets a worst-case score so
                # it is never selected, and we move on to the next plan —
                # rather than letting the exception propagate and trigger an
                # (expensive) full-data LOTUS fallback.
                logger.warning(
                    "[PhysicalPlanner] Plan %d/%d optimisation failed (%s) — "
                    "scoring worst-case and skipping.", i + 1, len(physical_plans), e,
                )
                result = {
                    "plan": pp, "score": float("-inf"), "metrics": {},
                    "history": [], "pareto_set": [], "hv_curve": [],
                    "selected_trial_id": -1, "feasible": False,
                    "violations": {}, "objective_term": getattr(
                        self.config, "objective_term", "scalar"),
                }
            score = float(result.get("score", float("-inf")))
            feasible = bool(result.get("feasible", True))
            logger.info(
                "[PhysicalPlanner] Plan %d/%d score=%.4f feasible=%s",
                i + 1, len(physical_plans), score, feasible,
            )

            # Store per-plan results for report access
            self.last_plan_results.append(result)

        def _score(i: int) -> float:
            return float(self.last_plan_results[i].get("score", float("-inf")))

        if constrained_mode:
            # Feasibility-first across plans, mirroring the optimizer's
            # per-plan trial selection: pick the highest-score plan among the
            # feasible ones. If no plan is feasible, fall back to the
            # closest-to-feasible plan (smallest total relative violation).
            # The per-plan score is the plain weighted utility (no penalty),
            # so feasibility must be enforced here, not via the score.
            feasible_idx = [
                i for i, r in enumerate(self.last_plan_results)
                if bool(r.get("feasible", False))
            ]
            logger.info(
                "[PhysicalPlanner] Constrained: %d/%d plan(s) feasible.",
                len(feasible_idx), len(self.last_plan_results),
            )
            if feasible_idx:
                best_idx = max(feasible_idx, key=_score)
            else:
                l_max = getattr(self.config, "latency_max", None)
                c_max = getattr(self.config, "cost_max", None)

                def _plan_rel_viol(i: int) -> float:
                    m = self.last_plan_results[i].get("metrics", {}) or {}
                    tot = 0.0
                    if l_max is not None and l_max > 0:
                        tot += max(0.0, (m.get("latency_full", 0.0) - l_max) / l_max)
                    if c_max is not None and c_max > 0:
                        tot += max(0.0, (m.get("cost_full", 0.0) - c_max) / c_max)
                    return tot

                best_idx = min(
                    range(len(self.last_plan_results)), key=_plan_rel_viol
                )
                logger.warning(
                    "[PhysicalPlanner] Constrained: no feasible plan; picking "
                    "closest-to-feasible plan %d.", best_idx + 1,
                )
        else:
            best_idx = max(range(len(self.last_plan_results)), key=_score)

        best_pp = self.last_plan_results[best_idx]["plan"]
        best_score = _score(best_idx)

        self.last_best_idx = best_idx
        winner_ops = " → ".join(
            f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
            for n in best_pp.plan.nodes
        )
        best_metrics = self.last_plan_results[best_idx].get("metrics", {})
        logger.info(
            "[PhysicalPlanner] Winner: Plan %d/%d (score=%.4f, Q=%.4f, cost=$%.6f, lat=%.2fs) → %s",
            best_idx + 1, len(physical_plans), best_score,
            best_metrics.get("quality", 0.0),
            best_metrics.get("cost", 0.0),
            best_metrics.get("latency", 0.0),
            winner_ops,
        )
        self._emit_bo_trace(best_idx)
        assert best_pp is not None  # guaranteed: physical_plans is non-empty (checked above)
        return best_pp

    def _emit_bo_trace(self, best_idx: int) -> None:
        """Append a per-trial validation-utility trace for this planner run to
        the JSONL at ``$CADENZA_BO_TRACE`` (no-op when unset). Used by the
        ablation experiment-1 harness to build BO-vs-baseline convergence
        curves: each plan's trials are recorded in order so the harness can
        take a running max over the cumulative trial budget.
        """
        import os
        path = os.environ.get("CADENZA_BO_TRACE")
        if not path:
            return
        try:
            import json
            import hashlib
            plans = []
            for r in self.last_plan_results:
                hist = sorted(
                    r.get("history", []) or [],
                    key=lambda h: h.get("trial_id", 0),
                )
                plans.append([float(h.get("score", float("nan"))) for h in hist])
            # Structural fingerprint of the selected plan (operator DAG +
            # CATALOG operator names) — used by the stability experiment to
            # measure selected-plan entropy across independent runs.
            try:
                win_plan = self.last_plan_results[best_idx]["plan"]
                fp_str = "|".join(
                    f"{n.op}:{getattr(n, 'name', '')}" for n in win_plan.plan.nodes
                )
                winner_fp = hashlib.md5(fp_str.encode()).hexdigest()[:12]
            except Exception:
                fp_str, winner_fp = "", ""
            record = {
                "sampler": getattr(self.config, "bo_sampler", "bo"),
                "seed": int(getattr(self.config, "bo_seed", 42)),
                "param_encoding": getattr(self.config, "param_encoding", "pct_softmax"),
                "bo_n_trials": int(getattr(self.config, "bo_n_trials", 0)),
                "plans": plans,
                "winner": int(best_idx),
                "winner_fingerprint": winner_fp,
                "winner_ops": fp_str,
            }
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:  # never let tracing break a run
            logger.warning("[PhysicalPlanner] BO trace emit failed: %s", e)
