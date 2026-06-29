"""
planner/physical/optimizer.py
───────────────────────────────────────────
PhysicalPlanOptimizer — tunes PhysicalPlan parameters via Bayesian Optimization.

Ported from lotus/cadenza/planner/physical/physical_plan_optimizer.py.

Key changes from the old version:
  - param space source: node.tune (TuneSpec) instead of PhysicalAssignment
  - param application: model_copy (immutable) instead of mutation
  - resource manager: injected, not global
  - engine: CadenzaEngine with router_fns kwarg
  - router_p param names: router_p0, router_p1, ... (no underscore before digit)
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import optuna
import pandas as pd

from cadenza.common.params import FloatParamSpec, IntParamSpec
from cadenza.common.physical import PhysicalPlan
from cadenza.execution.engine import CadenzaEngine
from cadenza.planner.physical.config import PhysicalConfig

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


class PhysicalPlanOptimizer:
    """Bayesian-optimizes tunable parameters for a PhysicalPlan.

    Usage::

        optimizer = PhysicalPlanOptimizer(config, engine, rm)
        result = optimizer.optimize(pp, val_df, gt_df)
        best_pp: PhysicalPlan = result["plan"]
    """

    def __init__(
        self,
        config: PhysicalConfig,
        engine: CadenzaEngine,
        rm: Any,
    ) -> None:
        self.config = config
        self.engine = engine
        self.rm = rm
        self._is_profiled = False
        self.max_cost = 1.0
        self.max_latency = 1.0

    # ── Baseline profiling ──────────────────────────────────────────────────

    def _profile_baseline(self, val_df: pd.DataFrame) -> None:
        """Estimate cost/latency baselines from a small LLM sample.

        Sends 3 sample rows through the default LLM (TextGeneration.default) to measure
        per-row cost and latency, then scales to the full validation set.
        These baselines are used for log-normalization in the BO objective.
        """
        if self._is_profiled or val_df.empty:
            return

        direct_model = getattr(self.config, "_direct_exec_model", None)
        if direct_model is None:
            return

        from cadenza.adapters.types import Message
        sample_df = val_df.head(min(3, len(val_df)))

        start_time = time.time()
        try:
            prompts = [
                [Message(role="user", content=str(row.values))]
                for _, row in sample_df.iterrows()
            ]
            direct_model.generate(prompts)
        except Exception:
            return

        sample_latency = time.time() - start_time
        # Estimate cost from token usage (rough: $0.15/1M input + $0.60/1M output for gpt-4.1-mini)
        scale_factor = len(val_df) / len(sample_df)
        self.max_latency = max(sample_latency * scale_factor / 2, 0.1)
        # Cost estimation: use latency as rough proxy scaled by typical $/s
        self.max_cost = max(self.max_latency * 0.001, 0.0001)

        self._is_profiled = True
        logger.info(
            "    > Baseline: MaxCost=$%.6f, MaxLat=%.2fs",
            self.max_cost, self.max_latency,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def optimize(
        self,
        pp: PhysicalPlan,
        validation_data: pd.DataFrame,
        ground_truth_data: pd.DataFrame,
        *,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, Any]:
        """Run BO to find the best TuneSpec values for pp.

        Returns:
            dict with keys:
              "plan"             : best PhysicalPlan (TuneSpec.value set)
              "score"            : weighted utility of best trial
              "metrics"          : {"quality", "cost", "latency"} of best trial
              "history"          : per-trial log records
              "pareto_set"       : Pareto-nondominated trial records
              "hv_curve"         : running HV after each completed trial
              "selected_trial_id": trial number of the selected trial
        """
        # Apply the routing parameterization (ablation experiment 2) so every
        # plan evaluation in this optimisation uses it.
        from cadenza.catalog.physical_operator import set_active_encoding
        set_active_encoding(getattr(self.config, "param_encoding", "pct_softmax"))

        def clamp01(x: float) -> float:
            return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)

        def dominates_max(
            a: Tuple[float, float, float], b: Tuple[float, float, float]
        ) -> bool:
            return (
                (a[0] >= b[0] and a[1] >= b[1] and a[2] >= b[2])
                and (a[0] > b[0] or a[1] > b[1] or a[2] > b[2])
            )

        def nondominated_indices_max(
            points: List[Tuple[float, float, float]]
        ) -> List[int]:
            nd = []
            for i, p in enumerate(points):
                dominated = any(
                    j != i and dominates_max(q, p)
                    for j, q in enumerate(points)
                )
                if not dominated:
                    nd.append(i)
            return nd

        def area2d_origin_rects(points_lc: List[Tuple[float, float]]) -> float:
            if not points_lc:
                return 0.0
            best_c: Dict[float, float] = {}
            for l, c in points_lc:
                l, c = clamp01(float(l)), clamp01(float(c))
                if c > best_c.get(l, 0.0):
                    best_c[l] = c
            pts_desc = sorted(best_c.items(), key=lambda x: x[0], reverse=True)
            kept: List[Tuple[float, float]] = []
            max_c = -1.0
            for l, c in pts_desc:
                if c > max_c:
                    kept.append((l, c))
                    max_c = c
            front = sorted(kept, key=lambda x: x[0])
            area = 0.0
            prev_l = 0.0
            for l, c in front:
                area += (l - prev_l) * c
                prev_l = l
            return float(area)

        def hypervolume_3d_max(
            points: List[Tuple[float, float, float]],
            ref: Tuple[float, float, float],
        ) -> float:
            if not points:
                return 0.0
            pts = [(clamp01(q), clamp01(lu), clamp01(cu)) for q, lu, cu in points]
            nd_idx = nondominated_indices_max(pts)
            nd_pts = sorted(
                [pts[i] for i in nd_idx], key=lambda p: p[0], reverse=True
            )
            hv = 0.0
            for i, (q_i, _, _) in enumerate(nd_pts):
                q_next = nd_pts[i + 1][0] if i + 1 < len(nd_pts) else 0.0
                thickness = q_i - q_next
                if thickness <= 0:
                    continue
                lc = [(p[1], p[2]) for p in nd_pts[: i + 1]]
                hv += thickness * area2d_origin_rects(lc)
            return float(hv)

        wq, wc, wl = self.config.effective_weights()

        def weighted_utility(q: float, c_norm: float, l_norm: float) -> float:
            penalty = 10.0 if q < 0.01 else 0.0
            return (
                wq * q
                - wc * c_norm
                - wl * l_norm
                - penalty
            )

        space_map = self._collect_param_space(pp)

        if not space_map:
            logger.info("    > No tunable parameters. Running single evaluation.")
            metrics = self._evaluate_plan(
                pp, validation_data, ground_truth_data, tables=tables
            )
            q = float(metrics.get("quality", 0.0))
            penalty = 10.0 if q < 0.01 else 0.0
            score = (
                wq * q
                - wc * 0.0
                - wl * 0.0
                - penalty
            )
            logger.info(
                "    > Single eval: Q=%.4f, Score=%.4f", q, score,
            )
            l_max = getattr(self.config, "latency_max", None)
            c_max = getattr(self.config, "cost_max", None)
            full_size = self._full_data_size(validation_data, tables)
            cost_full = float(metrics.get("cost_full", metrics.get("cost", 0.0)))
            lat_full = float(metrics.get("latency_full", metrics.get("latency", 0.0)))
            v_lat = (lat_full - float(l_max)) if l_max is not None else 0.0
            v_cost = (cost_full - float(c_max)) if c_max is not None else 0.0
            feasible = v_lat <= 0.0 and v_cost <= 0.0
            return {
                "plan": pp, "score": score, "metrics": metrics,
                "history": [], "pareto_set": [], "hv_curve": [],
                "selected_trial_id": -1,
                "feasible": bool(feasible),
                "violations": {"latency": v_lat, "cost": v_cost},
                "objective_term": (
                    "constrained" if (l_max is not None or c_max is not None)
                    else self.config.objective_term
                ),
                "_full_size": int(full_size),
            }

        # Auto-promote to constrained mode when the user supplied any limit.
        latency_max = getattr(self.config, "latency_max", None)
        cost_max = getattr(self.config, "cost_max", None)
        has_constraints = latency_max is not None or cost_max is not None

        objective_term = self.config.objective_term
        if has_constraints and objective_term != "constrained":
            logger.info(
                "    > latency_max/cost_max set → promoting objective_term "
                "from %r to 'constrained'.", objective_term,
            )
            objective_term = "constrained"

        logger.info(
            "    > Optimizing Plan (Trials=%d, Objective=%s)",
            self.config.bo_n_trials, objective_term,
        )

        self._profile_baseline(validation_data)
        log_max_cost = math.log1p(self.max_cost)
        log_max_latency = math.log1p(self.max_latency)

        def compute_norms(
            metrics: Dict[str, float]
        ) -> Tuple[float, float, float, float, float]:
            q = float(metrics.get("quality", 0.0))
            cost_raw = max(0.0, float(metrics.get("cost", 0.0)))
            lat_raw = max(0.0, float(metrics.get("latency", 0.0)))
            c_norm = clamp01(math.log1p(cost_raw) / log_max_cost if log_max_cost > 0 else 0.0)
            l_norm = clamp01(math.log1p(lat_raw) / log_max_latency if log_max_latency > 0 else 0.0)
            return q, cost_raw, lat_raw, c_norm, l_norm

        def to_hv_point(
            q: float, c_norm: float, l_norm: float
        ) -> Tuple[float, float, float]:
            if q < 0.01:
                return (0.0, 0.0, 0.0)
            return (clamp01(q), clamp01(1.0 - l_norm), clamp01(1.0 - c_norm))

        def run_trial(trial: optuna.Trial) -> Dict[str, Any]:
            flat_params: Dict[str, Any] = {}
            for nid, params_spec in space_map.items():
                for pname, spec in params_spec.items():
                    flat_key = f"{nid}__{pname}"
                    if isinstance(spec, IntParamSpec):
                        flat_params[flat_key] = trial.suggest_int(
                            flat_key, int(spec.low), int(spec.high),
                            step=int(spec.step),
                        )
                    else:
                        flat_params[flat_key] = trial.suggest_float(
                            flat_key, float(spec.low), float(spec.high)
                        )
            trial_pp = self._apply_optuna_params(pp, flat_params)
            metrics = self._evaluate_plan(
                trial_pp, validation_data, ground_truth_data, tables=tables
            )
            q, cost_raw, lat_raw, c_norm, l_norm = compute_norms(metrics)
            hv_pt = to_hv_point(q, c_norm, l_norm)
            cost_full = float(metrics.get("cost_full", cost_raw))
            lat_full = float(metrics.get("latency_full", lat_raw))
            trial.set_user_attr("metrics", {
                "quality": q, "cost": cost_raw, "latency": lat_raw,
                "cost_full": cost_full, "latency_full": lat_full,
                "llm_calls": metrics.get("llm_calls", 0),
                "llm_ratio": metrics.get("llm_ratio", 0.0),
            })
            trial.set_user_attr("normalized_metrics", {"q": q, "c": c_norm, "l": l_norm})
            trial.set_user_attr("hv_point", {"q": hv_pt[0], "l_u": hv_pt[1], "c_u": hv_pt[2]})
            # Constraint violation (≤0 means feasible). Stored even in non-
            # constrained modes so reports can flag budget overruns.
            v_lat = (lat_full - float(latency_max)) if latency_max is not None else 0.0
            v_cost = (cost_full - float(cost_max)) if cost_max is not None else 0.0
            trial.set_user_attr("violations", {"latency": v_lat, "cost": v_cost})
            trial.set_user_attr(
                "feasible", bool(v_lat <= 0.0 and v_cost <= 0.0),
            )
            return {
                "q": q, "cost_raw": cost_raw, "lat_raw": lat_raw,
                "c_norm": c_norm, "l_norm": l_norm, "hv_pt": hv_pt,
                "cost_full": cost_full, "lat_full": lat_full,
                "v_lat": v_lat, "v_cost": v_cost,
            }

        default_map = self._collect_default_param_values(pp)
        warmups = self._get_router_warmups(space_map, default_map)

        if objective_term == "scalar":
            def objective_scalar(trial: optuna.Trial) -> float:
                out = run_trial(trial)
                score = weighted_utility(out["q"], out["c_norm"], out["l_norm"])
                trial.set_user_attr("scalar_score", float(score))
                logger.info(
                    "      Trial %d: Score=%.4f (Q=%.4f, C_norm=%.4f, L_norm=%.4f)",
                    trial.number, score, out["q"], out["c_norm"], out["l_norm"],
                )
                return float(score)

            n_startup = 0 if warmups else 3
            sampler = self._build_sampler(n_startup, space_map, default_map)
            logger.info(
                "    > Scalar tuner sampler=%s",
                getattr(self.config, "bo_sampler", "bo"),
            )

            study = optuna.create_study(direction="maximize", sampler=sampler)
            # GridSampler is incompatible with enqueue_trial unless every grid
            # param is specified, so skip warm-starting for grid (it walks its
            # own deterministic grid anyway).
            if getattr(self.config, "bo_sampler", "bo") != "grid":
                for w in warmups[: max(0, self.config.bo_n_trials)]:
                    study.enqueue_trial(w)

            study.optimize(
                objective_scalar,
                n_trials=self.config.bo_n_trials,
            )

            selected_trial = study.best_trial
            selected_score = float(selected_trial.value)

        elif objective_term == "constrained":
            # Native constrained BO via Optuna's ``constraints_func``. The
            # objective is the plain weighted utility; feasibility is handled
            # as a *first-class constraint* (a separate GP per constraint
            # under BoTorch, feasibility-weighted acquisition) rather than
            # folded into the score with a hand-tuned penalty weight. This
            # removes the only magic constant the old soft-penalty path had
            # and makes selection genuinely feasibility-first.
            #
            # The constraint values are *relative* full-data violations
            # ((full - limit) / limit, ≤0 feasible) derived below from each
            # trial's extrapolated metrics. The join-aware extrapolation
            # (_extrapolate / _effective_full_size) is what makes those values
            # trustworthy enough to gate on — earlier linear extrapolation was
            # too noisy, which is why the previous implementation fell back to
            # a soft penalty instead.
            l_max = float(latency_max) if latency_max is not None else float("inf")
            c_max = float(cost_max) if cost_max is not None else float("inf")

            # Constraint values are *relative* violations ((full-limit)/limit),
            # so latency-seconds and cost-dollars share an O(1) scale and the
            # constraint GP isn't dominated by raw magnitudes. Capped to a
            # finite band so a failed trial (inf metrics) or a wildly-over plan
            # cannot blow up GP fitting; ≤0 means feasible.
            _VIOL_CAP = 10.0

            def _rel_constraint(full: float, limit: float) -> float:
                if not math.isfinite(limit) or limit <= 0:
                    return -1.0  # no active limit → trivially feasible
                if not math.isfinite(full):
                    return _VIOL_CAP  # failed trial → strongly infeasible
                rel = (float(full) - limit) / limit
                return max(-1.0, min(rel, _VIOL_CAP))

            def constraints_func(trial: optuna.trial.FrozenTrial):
                m = (trial.user_attrs or {}).get("metrics", {}) or {}
                # Always two constraints (latency, cost) for a stable signature.
                return (
                    _rel_constraint(m.get("latency_full", 0.0), l_max),
                    _rel_constraint(m.get("cost_full", 0.0), c_max),
                )

            def objective_constrained(trial: optuna.Trial) -> float:
                out = run_trial(trial)
                score = weighted_utility(out["q"], out["c_norm"], out["l_norm"])
                feasible = (out["v_lat"] <= 0.0) and (out["v_cost"] <= 0.0)
                trial.set_user_attr("scalar_score", float(score))
                logger.info(
                    "      Trial %d: Q=%.4f score=%.4f | lat_full=%.1fs (≤%s) | "
                    "cost_full=$%.4f (≤%s) | %s",
                    trial.number, out["q"], score,
                    out["lat_full"], f"{l_max:.1f}" if math.isfinite(l_max) else "∞",
                    out["cost_full"], f"{c_max:.4f}" if math.isfinite(c_max) else "∞",
                    "FEASIBLE" if feasible else "infeasible",
                )
                return float(score)

            n_startup = 0 if warmups else 3
            try:
                from optuna.integration import BoTorchSampler
                sampler = BoTorchSampler(
                    constraints_func=constraints_func,
                    n_startup_trials=n_startup, seed=42,
                )
            except Exception:
                logger.warning(
                    "BoTorchSampler (constrained) unavailable, falling back to "
                    "TPESampler."
                )
                sampler = optuna.samplers.TPESampler(
                    constraints_func=constraints_func,
                    n_startup_trials=n_startup, seed=42,
                )

            study = optuna.create_study(direction="maximize", sampler=sampler)
            for w in warmups[: max(0, self.config.bo_n_trials)]:
                study.enqueue_trial(w)

            study.optimize(
                objective_constrained,
                n_trials=self.config.bo_n_trials,
            )

            completed = [
                t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ]
            n_feasible = sum(
                1 for t in completed
                if (t.user_attrs or {}).get("feasible") is True
            )
            # Optuna's best_trial is feasibility-first: best objective among
            # feasible trials. When *no* trial is feasible it raises, so we
            # fall back to the closest-to-feasible trial (smallest total
            # relative violation — relative so seconds and dollars compare).
            try:
                selected_trial = study.best_trial
            except ValueError:
                def _total_rel_viol(t: optuna.trial.FrozenTrial) -> float:
                    m = (t.user_attrs or {}).get("metrics", {}) or {}
                    tot = 0.0
                    if latency_max is not None and l_max > 0:
                        tot += max(0.0, (m.get("latency_full", 0.0) - l_max) / l_max)
                    if cost_max is not None and c_max > 0:
                        tot += max(0.0, (m.get("cost_full", 0.0) - c_max) / c_max)
                    return tot
                selected_trial = min(completed, key=_total_rel_viol)
                logger.warning(
                    "    > Constrained: no feasible trial; falling back to "
                    "closest-to-feasible trial %d.", selected_trial.number,
                )
            selected_score = float(
                (selected_trial.user_attrs or {}).get("scalar_score", 0.0)
            )
            logger.info(
                "    > Constrained (native): %d/%d feasible trial(s); "
                "selected trial %d (Q=%.4f, score=%.4f, feasible=%s).",
                n_feasible, len(completed), selected_trial.number,
                float((selected_trial.user_attrs or {}).get("metrics", {}).get("quality", 0.0)),
                selected_score,
                (selected_trial.user_attrs or {}).get("feasible", False),
            )

        else:  # pareto_hv
            try:
                from optuna.samplers import NSGAIISampler
                sampler = NSGAIISampler(seed=42)
            except Exception:
                sampler = optuna.samplers.TPESampler(seed=42)

            def objective_pareto(trial: optuna.Trial):
                out = run_trial(trial)
                logger.info(
                    "      Trial %d: Obj=(Q=%.4f, L_u=%.4f, C_u=%.4f) "
                    "[raw: Q=%.4f, C=%.4f, L=%.4f]",
                    trial.number,
                    out["hv_pt"][0], out["hv_pt"][1], out["hv_pt"][2],
                    out["q"], out["c_norm"], out["l_norm"],
                )
                return out["hv_pt"]

            study = optuna.create_study(
                directions=["maximize", "maximize", "maximize"],
                sampler=sampler,
            )

            study.optimize(
                objective_pareto,
                n_trials=self.config.bo_n_trials,
            )

            pareto_trials = list(getattr(study, "best_trials", []))
            if not pareto_trials:
                pareto_trials = [
                    t for t in study.trials
                    if t.state == optuna.trial.TrialState.COMPLETE
                ]

            best_t = None
            best_u = -1e18
            for t in pareto_trials:
                nm = (t.user_attrs or {}).get("normalized_metrics", {}) or {}
                q = float(nm.get("q", 0.0))
                c_norm = float(nm.get("c", 0.0))
                l_norm = float(nm.get("l", 0.0))
                u = weighted_utility(q, c_norm, l_norm)
                if best_t is None or u > best_u:
                    best_t, best_u = t, u

            if not pareto_trials:
                raise RuntimeError(
                    "No completed trials in Pareto optimization. "
                    "All trials failed during plan execution."
                )
            selected_trial = best_t or pareto_trials[0]
            nm = (selected_trial.user_attrs or {}).get("normalized_metrics", {}) or {}
            selected_score = float(
                weighted_utility(
                    float(nm.get("q", 0.0)),
                    float(nm.get("c", 0.0)),
                    float(nm.get("l", 0.0)),
                )
            )

        best_pp = self._apply_optuna_params(pp, selected_trial.params)

        completed = sorted(
            [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
            key=lambda t: t.number,
        )

        ref = getattr(self.config, "hv_reference", (0.0, 0.0, 0.0))
        records: List[Dict[str, Any]] = []
        hv_points_prefix: List[Tuple[float, float, float]] = []
        hv_curve: List[float] = []

        for t in completed:
            m = (t.user_attrs or {}).get("metrics", {}) or {}
            nm = (t.user_attrs or {}).get("normalized_metrics", {}) or {}
            hp = (t.user_attrs or {}).get("hv_point", {}) or {}

            q = float(m.get("quality", 0.0))
            cost_raw = float(m.get("cost", 0.0))
            lat_raw = float(m.get("latency", 0.0))
            c_norm = float(nm.get("c", 0.0))
            l_norm = float(nm.get("l", 0.0))

            hv_pt = (
                clamp01(float(hp.get("q", 0.0))),
                clamp01(float(hp.get("l_u", 0.0))),
                clamp01(float(hp.get("c_u", 0.0))),
            )
            hv_points_prefix.append(hv_pt)

            nd_idx = nondominated_indices_max(hv_points_prefix)
            hv_t = hypervolume_3d_max([hv_points_prefix[i] for i in nd_idx], ref)
            hv_curve.append(float(hv_t))

            score = float(
                (t.user_attrs or {}).get(
                    "scalar_score", weighted_utility(q, c_norm, l_norm)
                )
            )
            viol = (t.user_attrs or {}).get("violations", {}) or {}
            records.append({
                "trial_id": t.number, "Q": q, "Latency(s)": lat_raw,
                "Cost($)": cost_raw, "L_norm": l_norm, "C_norm": c_norm,
                "L_u": hv_pt[1], "C_u": hv_pt[2], "Score": score,
                "HV@T": hv_t, "Selected": (t.number == selected_trial.number),
                "Lat_full(s)": float(m.get("latency_full", lat_raw)),
                "Cost_full($)": float(m.get("cost_full", cost_raw)),
                "V_lat": float(viol.get("latency", 0.0)),
                "V_cost": float(viol.get("cost", 0.0)),
                "Feasible": bool((t.user_attrs or {}).get("feasible", True)),
            })

        all_pts = [(float(r["Q"]), float(r["L_u"]), float(r["C_u"])) for r in records]
        nd_all = set(nondominated_indices_max(all_pts)) if all_pts else set()
        pareto_set = []
        for i, r in enumerate(records):
            r["Pareto"] = i in nd_all
            if r["Pareto"]:
                pareto_set.append(r)

        try:
            df_log = pd.DataFrame(records)
            cols = [
                "trial_id", "Q", "Latency(s)", "Cost($)", "L_norm", "C_norm",
                "L_u", "C_u", "Pareto", "HV@T", "Score", "Selected",
            ]
            cols = [c for c in cols if c in df_log.columns]
            logger.info("    > Trial Summary:\n%s", df_log[cols].to_string(index=False))
            logger.info(
                "    > Pareto Set (trial_ids): %s",
                [r["trial_id"] for r in pareto_set],
            )
            logger.info(
                "    > HV Curve: %s",
                [(i + 1, hv_curve[i]) for i in range(len(hv_curve))],
            )
        except Exception as e:
            logger.warning("    > Failed to pretty-print trial summary: %s", e)

        history_logs = []
        for idx, t in enumerate(completed):
            history_logs.append({
                "trial_id": t.number,
                "score": float(
                    (t.user_attrs or {}).get("scalar_score", 0.0)
                ) if objective_term in ("scalar", "constrained") else float("nan"),
                "params": self._unflatten_params(t.params),
                "metrics": (t.user_attrs or {}).get("metrics", {}),
                "normalized": (t.user_attrs or {}).get("normalized_metrics", {}),
                "hv_point": (t.user_attrs or {}).get("hv_point", {}),
                "violations": (t.user_attrs or {}).get("violations", {}),
                "feasible": bool((t.user_attrs or {}).get("feasible", True)),
                "is_pareto": t.number in {r["trial_id"] for r in pareto_set},
                "hv_at_T": hv_curve[idx] if idx < len(hv_curve) else 0.0,
                "duration_sec": (
                    (t.datetime_complete - t.datetime_start).total_seconds()
                    if t.datetime_complete and t.datetime_start else 0.0
                ),
            })

        best_metrics = (selected_trial.user_attrs or {}).get("metrics", {}) or {}
        logger.info(
            "    > Selected Trial: %d (Quality=%.4f, Cost=%.6f$, Latency=%.4fs)",
            selected_trial.number,
            best_metrics.get("quality", 0.0),
            best_metrics.get("cost", 0.0),
            best_metrics.get("latency", 0.0),
        )

        return {
            "plan": best_pp,
            "score": float(selected_score),
            "metrics": best_metrics,
            "history": history_logs,
            "pareto_set": pareto_set,
            "hv_curve": hv_curve,
            "selected_trial_id": selected_trial.number,
            "feasible": bool(
                (selected_trial.user_attrs or {}).get("feasible", True)
            ),
            "violations": (selected_trial.user_attrs or {}).get("violations", {}),
            "objective_term": objective_term,
        }

    # ── Param space helpers ───────────────────────────────────────────────────

    def _collect_param_space(
        self, pp: PhysicalPlan
    ) -> Dict[str, Dict[str, Any]]:
        """node_id → {param_name: FloatParamSpec|IntParamSpec} for any node with tune."""
        from cadenza.common.params import IntParamSpec as _IntPS, FloatParamSpec as _FloatPS
        result: Dict[str, Dict[str, Any]] = {}
        for node in pp.plan.nodes:
            if not getattr(node, "tune", None):
                continue
            specs: Dict[str, Any] = {}
            for k, v in node.tune.items():
                if v.param_type == "int":
                    specs[k] = _IntPS(low=int(v.range[0]), high=int(v.range[1]), step=v.step)
                else:
                    specs[k] = _FloatPS(low=v.range[0], high=v.range[1])
            result[node.id] = specs
        return result

    def _collect_default_param_values(
        self, pp: PhysicalPlan
    ) -> Dict[str, Dict[str, Any]]:
        """node_id → {param_name: default_float}."""
        result: Dict[str, Dict[str, Any]] = {}
        for node in pp.plan.nodes:
            if not getattr(node, "tune", None):
                continue
            result[node.id] = {k: v.default for k, v in node.tune.items()}
        return result

    def _apply_optuna_params(
        self, pp: PhysicalPlan, optuna_params: Dict[str, Any]
    ) -> PhysicalPlan:
        """Return a new PhysicalPlan with TuneSpec.value set from optuna_params.

        Key format: ``{node_id}__{param_name}``.
        Original plan is not mutated.
        """
        new_nodes = {n.id: n.model_copy(deep=True) for n in pp.plan.nodes}
        for flat_key, val in optuna_params.items():
            if "__" not in flat_key:
                continue
            nid, pname = flat_key.split("__", 1)
            if nid in new_nodes and pname in new_nodes[nid].tune:
                new_nodes[nid].tune[pname] = new_nodes[nid].tune[pname].model_copy(
                    update={"value": float(val)}
                )
        new_plan = pp.plan.model_copy(update={"nodes": list(new_nodes.values())})
        return PhysicalPlan(
            plan=new_plan, router_fns=pp.router_fns, output=pp.output
        )

    def _unflatten_params(
        self, flat_params: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        structured: Dict[str, Dict[str, Any]] = {}
        for key, val in flat_params.items():
            if "__" in key:
                owner, pname = key.split("__", 1)
                structured.setdefault(owner, {})[pname] = val
        return structured

    # ── Router warmup trials ──────────────────────────────────────────────────

    def _sorted_router_param_keys(
        self, params_spec: Dict[str, FloatParamSpec]
    ) -> List[str]:
        """Return router_p* param keys sorted by index (router_p0 < router_p1 < ...)."""
        keys = [k for k in (params_spec or {}) if re.match(r"^router_p\d+$", k)]
        return sorted(keys, key=lambda k: int(re.search(r"\d+", k).group()))

    def _build_router_warmup_trials(
        self,
        space_map: Dict[str, Dict[str, FloatParamSpec]],
        default_map: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        A = 5.0  # router_p range is [-5, 5]

        def _logit(p: float) -> float:
            eps = 1e-6
            if not math.isfinite(p):
                p = 0.5
            p = min(1.0 - eps, max(eps, p))
            return math.log(p / (1.0 - p))

        def _vec_all_cheap(k: int) -> List[float]:
            return [A] * k

        def _vec_uniform(k: int) -> List[float]:
            n = k + 1
            ts = [float(i + 1) / float(n) for i in range(k)]
            p: List[float] = []
            prev = 0.0
            for target in ts:
                denom = 1.0 - prev
                inc = (target - prev) / denom if denom > 1e-12 else 0.5
                p.append(_logit(inc))
                prev = target
            return p

        def _vec_slight_expensive(k: int, tail_frac: float = 0.10) -> List[float]:
            if k <= 0:
                return []
            tail_frac = min(0.90, max(1e-6, tail_frac))
            t0 = 1.0 - tail_frac
            ts = [t0 + tail_frac * float(i) / float(k) for i in range(k)]
            p: List[float] = []
            prev = 0.0
            for target in ts:
                denom = 1.0 - prev
                inc = (target - prev) / denom if denom > 1e-12 else 0.5
                p.append(_logit(inc))
                prev = target
            return p

        pattern_fns = [
            ("uniform", _vec_uniform),
            ("all_cheap", _vec_all_cheap),
            ("slight_expensive", _vec_slight_expensive),
        ]

        owners = [
            (nid, ps, self._sorted_router_param_keys(ps))
            for nid, ps in (space_map or {}).items()
            if self._sorted_router_param_keys(ps)
        ]
        if not owners:
            return []

        warmups: List[Dict[str, Any]] = []
        for _pname, make_vec in pattern_fns:
            flat: Dict[str, Any] = {}
            for nid, ps, router_keys in owners:
                dvals = (default_map or {}).get(nid, {}) or {}

                # non-router params: vary across warmup patterns
                # Use low/mid/high to explore threshold-sensitive params
                non_router_keys = [p for p in ps if not p.startswith("router_")]
                pattern_idx = pattern_fns.index((_pname, make_vec))
                for pname in non_router_keys:
                    spec = ps[pname]
                    low, high = spec.low, spec.high
                    # Cycle through low, mid, high across warmup patterns
                    if pattern_idx % 3 == 0:
                        v0 = low + (high - low) * 0.1   # low
                    elif pattern_idx % 3 == 1:
                        v0 = (low + high) / 2.0          # mid (default)
                    else:
                        v0 = low + (high - low) * 0.9   # high
                    v0 = min(high, max(low, v0))
                    flat[f"{nid}__{pname}"] = v0

                # router_p* params
                k = len(router_keys)
                vec = make_vec(k)
                for i, rk in enumerate(router_keys):
                    spec = ps[rk]
                    raw = float(vec[i]) if i < len(vec) else 0.0
                    flat[f"{nid}__{rk}"] = min(spec.high, max(spec.low, raw))

            warmups.append(flat)

        # deduplicate
        seen: set = set()
        out: List[Dict[str, Any]] = []
        for d in warmups:
            key = json.dumps(d, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                out.append(d)
        return out

    def _get_router_warmups(
        self,
        space_map: Dict[str, Dict[str, FloatParamSpec]],
        default_map: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        warmups = self._build_router_warmup_trials(space_map, default_map)
        if warmups:
            logger.info("    > Enqueue router warmups: %d", len(warmups))
        return warmups

    # ── Sampler selection (ablation exp 1: BO vs random/Sobol/grid) ───────────

    def _build_sampler(self, n_startup: int, space_map, default_map=None):
        """Return the Optuna sampler for the scalar objective per
        ``config.bo_sampler``. All samplers share the same search space and
        trial budget so the comparison is apples-to-apples.
        """
        name = getattr(self.config, "bo_sampler", "bo")
        seed = int(getattr(self.config, "bo_seed", 42))
        if name == "random":
            return optuna.samplers.RandomSampler(seed=seed)
        if name == "sobol":
            return optuna.samplers.QMCSampler(
                qmc_type="sobol", scramble=True, seed=seed,
            )
        if name == "grid":
            search_space = self._build_grid_search_space(
                space_map, default_map or {}, max_dims=3,
                n_trials=self.config.bo_n_trials,
            )
            if search_space:
                return optuna.samplers.GridSampler(search_space, seed=seed)
            logger.warning(
                "    > grid sampler: empty search space, using RandomSampler."
            )
            return optuna.samplers.RandomSampler(seed=seed)
        # default: "bo"
        try:
            from optuna.integration import BoTorchSampler
            return BoTorchSampler(n_startup_trials=n_startup, seed=seed)
        except Exception:
            logger.warning(
                "BoTorchSampler unavailable, falling back to TPESampler. "
                "Install botorch for better sample efficiency."
            )
            return optuna.samplers.TPESampler(n_startup_trials=n_startup, seed=seed)

    def _build_grid_search_space(self, space_map, default_map, max_dims: int = 3, n_trials: int = 20):
        """Coarse grid for GridSampler. GridSampler requires EVERY suggested
        param to be in the search space, so we include all of them: the first
        ``max_dims`` (sorted by key for determinism) get a multi-point grid;
        the rest are pinned to a single value (their warm-start default), i.e.
        "grid over the top dims, hold the others fixed". Points-per-dim are
        chosen so the grid size is on the order of the trial budget.
        """
        import numpy as np

        flat = sorted(
            (
                (f"{nid}__{pname}", spec, (default_map.get(nid, {}) or {}).get(pname))
                for nid, ps in (space_map or {}).items()
                for pname, spec in ps.items()
            ),
            key=lambda t: t[0],
        )
        if not flat:
            return {}
        k = min(max_dims, len(flat))
        pts = max(2, int(round(n_trials ** (1.0 / k)))) if k else 2
        space = {}
        for i, (key, spec, dflt) in enumerate(flat):
            if i < max_dims:
                if isinstance(spec, IntParamSpec):
                    lo, hi = int(spec.low), int(spec.high)
                    vals = sorted({int(round(v)) for v in np.linspace(lo, hi, pts)})
                else:
                    lo, hi = float(spec.low), float(spec.high)
                    vals = [float(v) for v in np.linspace(lo, hi, pts)]
            else:
                # pinned to the warm-start default (mid-range if unknown)
                d = dflt if dflt is not None else (float(spec.low) + float(spec.high)) / 2.0
                vals = [float(d)]
            space[key] = vals
        return space

    # ── Plan evaluation ───────────────────────────────────────────────────────

    def _full_data_size(
        self,
        val_df: pd.DataFrame,
        tables: Optional[Dict[str, pd.DataFrame]],
    ) -> int:
        """Largest table in ``tables`` (the production input). Falls back to
        the validation sample size when no tables are passed.
        """
        if tables:
            sizes = [len(v) for v in tables.values() if v is not None]
            if sizes:
                return max(sizes)
        return max(len(val_df), 1)

    def _node_card_scales(
        self,
        pp: PhysicalPlan,
        val_df: pd.DataFrame,
        tables: Optional[Dict[str, pd.DataFrame]],
    ) -> Dict[str, float]:
        """Per-node cardinality scale factor (full-data card / sample card).

        Every SCAN table is bound to the validation sample during BO, so a
        scan's scale is ``len(full_table) / len(val_df)``. Scale then
        propagates through the plan DAG by operator semantics:

        - single-input ops (FILTER / MAP / PROJECT / CATALOG / ...) inherit
          their input's scale — selectivity is assumed scale-invariant;
        - JOIN / SEMI_JOIN / ANTI_JOIN take the **product** of their two
          branch scales — the candidate set is a cartesian product, so its
          cardinality grows multiplicatively, not linearly;
        - UNION / other multi-input ops take the max branch scale (additive
          cardinality is dominated by the largest branch).

        This is what lets a join plan extrapolate quadratically while a pure
        filter/map plan stays linear. It assumes the join candidate set is the
        cartesian product (the canonical "oracle scores every pair" plan); a
        keyed equi-join that never materialises the cross product would make
        the product scale an over-estimate.
        """
        from cadenza.common.logical import node_inputs

        id_map = {n.id: n for n in pp.plan.nodes}
        n_sample = float(max(len(val_df), 1))
        scales: Dict[str, float] = {}

        def _scale(nid: str) -> float:
            if nid in scales:
                return scales[nid]
            # Sentinel breaks any accidental cycle (plans are DAGs, so a
            # well-formed plan never reads this back).
            scales[nid] = 1.0
            node = id_map.get(nid)
            if node is None:
                scales[nid] = 1.0
                return 1.0
            if node.op == "SCAN":
                table = getattr(node, "table", None)
                if tables and table in tables and tables[table] is not None:
                    full = float(len(tables[table]))
                else:
                    full = n_sample
                s = full / n_sample
            else:
                parents = [p for p in node_inputs(node) if p in id_map]
                if not parents:
                    s = 1.0
                elif node.op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
                    s = 1.0
                    for p in parents:
                        s *= _scale(p)
                else:
                    s = max(_scale(p) for p in parents)
            scales[nid] = s
            return s

        for n in pp.plan.nodes:
            _scale(n.id)
        return scales

    def _effective_full_size(
        self,
        pp: PhysicalPlan,
        val_df: pd.DataFrame,
        tables: Optional[Dict[str, pd.DataFrame]],
        cascade_stats: Dict[str, Any],
    ) -> float:
        """Effective full-data "size" handed to :meth:`_extrapolate`.

        ``_extrapolate`` scales sample cost/latency by ``full_size /
        sample_size``. To make that ratio reflect the real growth of work
        (which is super-linear for joins) we weight each work-bearing node's
        cardinality scale by the rows it actually processed on the sample
        (``rows_in`` from ``cascade_stats``):

            eff_scale = Σ_node (rows_in_node · node_scale) / Σ_node rows_in_node
            eff_full_size = len(val_df) · eff_scale

        A join's CATALOG stage carries a huge ``rows_in`` (the sampled
        cartesian) *and* a product scale, so it dominates the average and the
        projection becomes quadratic; an all-filter plan keeps every stage
        linear and the average collapses back to len(full)/len(val_df).

        Falls back to :meth:`_full_data_size` (plain max-table linear scale)
        when there are no work-bearing stages to weight.
        """
        n_sample = max(len(val_df), 1)
        node_scales = self._node_card_scales(pp, val_df, tables)
        sample_work = 0.0
        full_work = 0.0
        for nid, stage_list in (cascade_stats or {}).items():
            rows = float(sum(cs.get("rows_in", 0) for cs in stage_list))
            if rows <= 0:
                continue
            s = node_scales.get(nid, float(self._full_data_size(val_df, tables)) / n_sample)
            sample_work += rows
            full_work += rows * s
        if sample_work <= 0:
            return float(self._full_data_size(val_df, tables))
        eff_scale = full_work / sample_work
        return float(n_sample) * eff_scale

    def _extrapolate(
        self,
        wall_time: float,
        actual_llm_runtime: float,
        estimated_llm_latency: float,
        cost_sample: float,
        sample_size: int,
        full_size: float,
    ) -> Tuple[float, float]:
        """Project sample (cost, latency) → full-data (cost, latency).

        ``full_size`` is the *effective* full-data work size from
        :meth:`_effective_full_size` (already join-aware), so the single
        ``scale = full_size / sample_size`` here is applied to both cost and
        latency. This shared scalar assumes per-row work is roughly uniform
        across the plan's cascade stages; a plan that mixes a linear pre-join
        stage with a quadratic post-join stage is projected by the rows-in
        weighted blend, which over-projects the cheaper stage somewhat.

        Cost scales linearly (no margin — cost is deterministic in token×rate).
        Latency is split into LLM (RPM-bound) and local (worker-bound) parts;
        each is scaled independently. LLM part is further divided by
        ``concurrency_factor``. ``safety_margin`` is applied to the latency
        projection only — that's where small-sample noise actually matters.
        """
        if sample_size <= 0:
            return float("inf"), float("inf")
        scale = float(full_size) / float(sample_size)

        cost_full = cost_sample * scale

        local_lat_sample = max(wall_time - actual_llm_runtime, 0.0)
        local_lat_full = local_lat_sample * scale
        conc = max(float(self.config.concurrency_factor), 1.0)
        llm_lat_full = estimated_llm_latency * scale / conc
        latency_full = local_lat_full + llm_lat_full

        margin = max(float(self.config.safety_margin), 1.0)
        return cost_full, latency_full * margin

    def _evaluate_plan(
        self,
        pp: PhysicalPlan,
        val_df: pd.DataFrame,
        gt_df: pd.DataFrame,
        *,
        tables: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, float]:
        start_time = time.time()
        try:
            # Build tables_map: val_df for all SCAN tables.
            # BO must evaluate on the validation sample (not full data) so that
            # the quality evaluator can compare against the oracle GT which was
            # generated from the same sample.
            scan_tables = {n.table for n in pp.plan.nodes if n.op == "SCAN"}
            tables_map: Dict[str, Any] = {name: val_df for name in scan_tables}
            # Only add user tables that aren't already covered by val_df
            if tables:
                for k, v in tables.items():
                    if k not in scan_tables:
                        tables_map[k] = v

            # Reset latency accumulators on LLM resources before each trial
            # so that both estimated and actual are scoped to this trial only.
            from cadenza.resource.bridges import LLMAdapterResource
            for resource in self.rm._registry.values():
                if isinstance(resource, LLMAdapterResource):
                    resource._accumulated_estimated_latency = 0.0
                    resource._accumulated_runtime_seconds = 0.0

            with self.rm.track_cost() as tracker:
                result = self.engine.execute(
                    pp.plan, tables_map, router_fns=pp.router_fns
                )
            profile = tracker.profile()
            cost = float(profile.total_cost_usd)
            wall_time = time.time() - start_time

            # Collect estimated production LLM latency from cache layer.
            # Each LLM generate() call accumulates estimated_latency_sec
            # (= max(per-request latency) for the batch, even for cache hits).
            estimated_llm_latency = 0.0
            actual_llm_runtime = 0.0
            for rname, resource in self.rm._registry.items():
                if isinstance(resource, LLMAdapterResource):
                    est = getattr(resource, '_accumulated_estimated_latency', 0.0)
                    act = resource._accumulated_runtime_seconds
                    logger.debug(
                        "LLM resource %s: estimated_latency=%.4f, actual_runtime=%.4f",
                        rname, est, act,
                    )
                    estimated_llm_latency += est
                    actual_llm_runtime += act

            # Production latency = (wall_time - actual_llm) + estimated_llm
            # wall_time includes local model + actual LLM (fast if cached).
            # Replace actual LLM portion with estimated production LLM time.
            if estimated_llm_latency > 0:
                latency = (wall_time - actual_llm_runtime) + estimated_llm_latency
                latency = max(latency, 0.01)  # guard against negative
            else:
                latency = wall_time
            quality = 0.0
            if self.config.quality_evaluator is not None:
                quality = float(self.config.quality_evaluator(result.output, gt_df))

            # Collect cascade stats for reporting
            cascade_stats = getattr(result, "cascade_stats", {}) or {}
            total_rows = len(val_df)
            llm_calls = 0
            for _nid, stage_list in cascade_stats.items():
                for cs in stage_list:
                    if cs["role"] == "general_purpose":
                        llm_calls += cs["rows_in"]
            llm_ratio = llm_calls / total_rows if total_rows else 0.0

            # Join-aware projection: weight each work-bearing node's cardinality
            # scale by the rows it processed on the sample, so join plans
            # extrapolate super-linearly (cartesian) while filter/map plans
            # stay linear. Falls back to the linear max-table size otherwise.
            full_size = self._effective_full_size(
                pp, val_df, tables, cascade_stats
            )
            cost_full, latency_full = self._extrapolate(
                wall_time=wall_time,
                actual_llm_runtime=actual_llm_runtime,
                estimated_llm_latency=estimated_llm_latency,
                cost_sample=cost,
                sample_size=len(val_df),
                full_size=full_size,
            )

            return {
                "quality": quality, "cost": cost, "latency": latency,
                "cost_full": cost_full, "latency_full": latency_full,
                "full_size": int(full_size), "sample_size": int(len(val_df)),
                "llm_calls": llm_calls, "llm_ratio": llm_ratio,
            }

        except Exception as e:
            logger.warning("      [Fail] Plan execution failed: %s", e)
            # Return worst-case metrics so failed plans are never selected.
            # latency=inf ensures they rank last on the Pareto front.
            return {
                "quality": 0.0,
                "cost": float("inf"), "latency": float("inf"),
                "cost_full": float("inf"), "latency_full": float("inf"),
            }
