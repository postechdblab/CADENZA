"""
Physical Operator — Router + Cascade execution template.

Architecture:
  PhysicalOperator(router_fn, stages, op_type)
    - router_fn  : df → float[] scores, used to assign each row a start stage
                   via percentile bucketing (LatentScalarRouter convention).
    - stages     : [EnrichmentStage*, ScoreStage | BinaryStage | ..., AlwaysStage]
                   EnrichmentStage(s): optional, always run first on all rows to add
                   columns needed by downstream stages (e.g. language detection before
                   translation).  Must precede all routable stages.
                   Routable stages execute via router + cascade; last must be AlwaysStage.
    - op_type    : "MAP" (default) | "FLAT_MAP" (1→N row expansion).
    - explode_col: For FLAT_MAP, the name of the intermediate list-of-dicts column.
                   Stages store results there (None if empty); execute() explodes it
                   after cascade and normalises each dict into output columns.
    - param_space: auto-built by build_param_space(stages).
                   router_p{i} — logit params in [-5, 5] for softmax routing
                                 (counts only routable stages).
                   cascade_t{i} — threshold params in [0, 1] for quality gating
                                  (only for cascadable routable stages, excl. last).
"""

from __future__ import annotations

import logging
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd

from cadenza.common.params import FloatParamSpec


# ── Backends ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ResourceBackend:
    """Delegates execution to a registered ML resource via rm.get(spec).

    Use for any stage that requires an ML model (including LLMs).
    """
    spec: object  # TaskSpec — kept as 'object' to avoid circular imports


@dataclass(frozen=True)
class FnBackend:
    """Delegates execution to a plain Python function (no ML model required).

    Use only for stages with pure Python logic (regex parsers, string splitting,
    heuristics, etc.) that require no ML resource manager.

    fn signature: (df: pd.DataFrame) -> pd.DataFrame
    The df received is the output of _prepare_input (after input_col_map +
    prepare_input_fn have been applied).
    """
    fn: Callable[[pd.DataFrame], pd.DataFrame]


Backend = ResourceBackend | FnBackend


# ── Stage base ────────────────────────────────────────────────────────────────

@dataclass
class Stage(ABC):
    """Abstract base for a single execution unit within a PhysicalOperator.

    Column mapping convention (applied in order):
      Input:
        1. input_col_map      — simple rename: binding-slot col → resource field
        2. prepare_input_fn   — complex transform: params → new columns, etc.
      Output:
        1. output_col_map     — simple rename: resource output field → result col
        2. post_process_fn    — complex transform: e.g. JSON parsing from LLM,
                                entity list explode for FLAT_MAP operators

    Note: The Stage always receives a df whose column names match
    LogicalOpSpec.bindings (the Execution Engine handles user col → binding rename).
    """

    role: Literal["specialized", "general_purpose", "symbolic"]
    backend: Backend  # required — exactly one of ResourceBackend | FnBackend

    input_col_map: dict[str, str] = field(default_factory=dict, kw_only=True)
    prepare_input_fn: Optional[Callable[[pd.DataFrame, dict], pd.DataFrame]] = field(
        default=None, kw_only=True
    )
    output_col_map: dict[str, str] = field(default_factory=dict, kw_only=True)
    post_process_fn: Optional[
        Callable[[pd.DataFrame, pd.DataFrame, dict], pd.DataFrame]
    ] = field(default=None, kw_only=True)

    # ── Abstract interface ────────────────────────────────────────────────────

    @property
    @abstractmethod
    def cascadable(self) -> bool:
        """True → participates in cascade quality gating; False → always accepts."""

    @abstractmethod
    def _quality(self, df: pd.DataFrame) -> np.ndarray:
        """Return per-row quality signal as float[] in [0, 1]."""

    # ── Execution pipeline ────────────────────────────────────────────────────

    def _prepare_input(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = df.rename(columns=self.input_col_map)
        if self.prepare_input_fn is not None:
            prepared = self.prepare_input_fn(prepared)
        return prepared

    def _invoke(self, prepared: pd.DataFrame, rm) -> pd.DataFrame:
        if isinstance(self.backend, ResourceBackend):
            resource = rm.get(self.backend.spec)
            return resource.predict_batch(prepared)
        else:  # FnBackend
            return self.backend.fn(prepared)

    def _apply_output(
        self, raw: pd.DataFrame, original_df: pd.DataFrame,
    ) -> pd.DataFrame:
        result = original_df.copy()
        for col in raw.columns:
            dst = self.output_col_map.get(col, col)
            result[dst] = raw[col].values
        if self.post_process_fn is not None:
            result = self.post_process_fn(raw, result)
        return result

    def run(
        self, df: pd.DataFrame, params: dict, rm
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Execute stage and return (result_df, quality_per_row).

        params is injected into df.attrs["_params"] so prepare/post functions
        can access it without a separate argument.
        """
        df = df.copy()
        df.attrs["_params"] = params
        prepared = self._prepare_input(df)
        raw = self._invoke(prepared, rm)
        result = self._apply_output(raw, df)
        quality = self._quality(result)
        return result, quality


# ── Concrete Stage types ──────────────────────────────────────────────────────

@dataclass
class ScoreStage(Stage):
    """Stage whose quality signal is a continuous score column.

    quality = df[score_col] clipped to [0, 1].
    cascadable = True → rows with score < cascade_t fall through to next stage.
    """

    score_col: str  # column in result_df holding the quality score [0, 1]

    @property
    def cascadable(self) -> bool:
        return True

    def _quality(self, df: pd.DataFrame) -> np.ndarray:
        if self.score_col not in df.columns:
            return np.zeros(len(df))
        return (
            pd.to_numeric(df[self.score_col], errors="coerce")
            .fillna(0.0)
            .clip(0.0, 1.0)
            .to_numpy()
        )


@dataclass
class BinaryStage(Stage):
    """Stage whose quality signal is binary: 1.0 if output_col is non-null, else 0.0.

    cascadable = True → rows where output_col is null fall through to next stage.
    """

    output_col: str  # column in result_df that holds the primary output

    @property
    def cascadable(self) -> bool:
        return True

    def _quality(self, df: pd.DataFrame) -> np.ndarray:
        if self.output_col not in df.columns:
            return np.zeros(len(df))
        return df[self.output_col].notna().astype(float).to_numpy()


@dataclass
class AlwaysStage(Stage):
    """Stage that unconditionally accepts all rows. Must be the last routable stage.

    cascadable = False → no cascade_t parameter is generated for this stage.
    Note: 'always accepts' means no quality gate, not that execution cannot fail.
          Any exception propagates and causes execute() to return (None, error).

    If ``optional=True`` and this is the terminal routable stage, a single
    BO param ``gp_skip`` ∈ [0, 1] is generated. When the BO chooses
    ``gp_skip >= 0.5``, the dispatcher entirely *bypasses* this stage —
    rows that would have been routed here are dropped (rejected) instead
    of incurring the (typically expensive LLM) call. This lets BO explore
    the "no-LLM-fallback" Pareto endpoint when a cheaper specialized
    stage's binary verdict is acceptable.
    """

    optional: bool = False

    @property
    def cascadable(self) -> bool:
        return False

    def _quality(self, df: pd.DataFrame) -> np.ndarray:
        return np.ones(len(df))


@dataclass
class EnrichmentStage(Stage):
    """Preprocessing-only stage — enriches all rows with new columns before routing.

    Runs on ALL remaining rows before the router and cascade stages execute.
    Must precede all routable stages (ScoreStage, BinaryStage, AlwaysStage).
    Does not generate router_p or cascade_t BO parameters.

    Use case: when a downstream Stage's input requires ML preprocessing,
    e.g. language detection (ResourceBackend) before translation so that the
    translation Stage has a '_src_lang' column available in working_df.

    Execution order in PhysicalOperator.execute():
      1. All EnrichmentStages run sequentially on ALL rows → columns merged into
         working_df.
      2. router_fn is called on working_df (enriched data).
      3. Routable stages execute via router + cascade using working_df.

    cascadable = False → no cascade_t generated.
    quality always 1.0 (nominal; never used for gating).
    """

    @property
    def cascadable(self) -> bool:
        return False

    def _quality(self, df: pd.DataFrame) -> np.ndarray:
        return np.ones(len(df))


# ── Routing helpers ───────────────────────────────────────────────────────────

# Routing parameterization (ablation experiment 2). One of:
#   pct_softmax (default) | pct_ordered | raw_softmax | raw_ordered
#   scale:    pct  → score → percentile rank (validation CDF)
#             raw  → score used directly (backend raw confidence)
#   cutpoint: softmax → cumsum(softmax(logits))   (mass-parameterised)
#             ordered → sort(sigmoid(logits))      (independent sorted cutpoints)
# The BO param space is identical across encodings (router_p* logits in
# [-5, 5]); only the interpretation below changes — so a single set of frozen
# candidate plans can be reused across all four variants.
_ACTIVE_ENCODING = "pct_softmax"


def set_active_encoding(encoding: str) -> None:
    """Set the routing parameterization used by _score_to_stage."""
    global _ACTIVE_ENCODING
    _ACTIVE_ENCODING = encoding or "pct_softmax"


def _score_to_stage(scores: np.ndarray, logits: list[float]) -> np.ndarray:
    """Assign each row a start-stage index. The scale (pct/raw) and cutpoint
    parameterization (softmax/ordered) follow ``_ACTIVE_ENCODING``; the default
    pct_softmax reproduces the original percentile-bucketing + softmax-mass
    convention.

    Args:
        scores: float[] in [0, 1], length = n_rows. Higher score → row is
                "easier" → routed to an earlier (faster/specialized) stage.
        logits: length = n_routable_stages - 1. BO params router_p0 … router_p{n-2}.

    Returns:
        int[] of length n_rows, values in [0, n_routable_stages-1].
    """
    n = len(scores)
    if n == 0:
        return np.array([], dtype=int)

    n_stages = len(logits) + 1
    if n_stages == 1:
        return np.zeros(n, dtype=int)

    enc = _ACTIVE_ENCODING
    use_percentile = not enc.startswith("raw")
    ordered = enc.endswith("ordered")

    # Step 1: scale — percentile rank (with tie-break jitter) or raw score.
    scores_s = pd.Series(scores, dtype=float).clip(0.0, 1.0)
    if use_percentile:
        jitter = (np.arange(n, dtype="float64") % 1_000_000) * 1e-12
        x = (scores_s + jitter).rank(method="average", pct=True).fillna(0.0).to_numpy()
    else:
        x = scores_s.to_numpy()

    # Step 2: cutpoints in [0, 1].
    cut = np.clip(np.array(logits, dtype=float), -5.0, 5.0)
    if ordered:
        # Independent cutpoints, sorted to enforce monotonicity.
        thresholds = np.sort(1.0 / (1.0 + np.exp(-cut)))
    else:
        # Softmax-mass: cumulative sum of stage allocation proportions.
        all_logits = np.append(cut, 0.0)
        exp_l = np.exp(all_logits - np.max(all_logits))
        probs = exp_l / np.sum(exp_l)
        thresholds = np.cumsum(probs)[:-1]
    thresholds = np.clip(thresholds, 0.0, 1.0 - 1e-12)

    # Step 3: assign stage index.
    return np.digitize(x, thresholds).astype(int)


def _constant_router(df: pd.DataFrame) -> np.ndarray:
    """Stub router: returns 0.5 for every row.

    Used until the Data-Aware Router is synthesized by the Physical Planner.
    BO will learn router_p values relative to this uniform baseline.
    """
    return np.full(len(df), 0.5)


# ── Param space builder ───────────────────────────────────────────────────────

def build_param_space(stages: list[Stage]) -> dict[str, FloatParamSpec]:
    """Auto-generate the BO search space from the stage list.

    EnrichmentStage is excluded — it never generates routing or cascade params.

    Generated params (over routable stages only):
      router_p{i}  : one logit per routable stage transition (i = 0 … n_routable-2)
                     FloatParamSpec(low=-5.0, high=5.0)
      cascade_t{i} : one threshold per cascadable non-last routable stage
                     FloatParamSpec(low=0.0, high=1.0)

    AlwaysStage never produces a cascade_t (cascadable=False).
    The last routable stage never produces a cascade_t regardless of type.
    """
    param_space: dict[str, FloatParamSpec] = {}
    routable = [s for s in stages if not isinstance(s, EnrichmentStage)]
    n = len(routable)

    for i in range(n - 1):
        param_space[f"router_p{i}"] = FloatParamSpec(low=-5.0, high=5.0)

    for i, stage in enumerate(routable[:-1]):  # exclude last routable stage
        if stage.cascadable:
            param_space[f"cascade_t{i}"] = FloatParamSpec(low=0.0, high=1.0)

    # Optional terminal AlwaysStage: BO can decide to skip it entirely.
    if routable and isinstance(routable[-1], AlwaysStage) and getattr(routable[-1], "optional", False):
        param_space["gp_skip"] = FloatParamSpec(low=0.0, high=1.0)

    return param_space


# ── PhysicalOperator ──────────────────────────────────────────────────────────

@dataclass
class PhysicalOperator:
    """Unified physical operator: router-based dispatch + cascade quality gating.

    Usage:
        op = PhysicalOperator(stages=[...])
        result_df, err = op.execute(df, params, rm)

    param_space is auto-built from stages in __post_init__.

    Execution flow:
      1. EnrichmentStage(s): run sequentially on all rows, fold columns into
         working_df.  Router operates on enriched working_df.
      2. Router: _score_to_stage(router_fn(working_df), logits) → start_stage per row.
      3. Cascade: routable stages execute in order; rows cascade when quality < t.
    """

    stages: list[Stage]
    op_type: Literal["MAP", "FLAT_MAP"] = "MAP"
    explode_col: str = ""
    router_fn: Callable[[pd.DataFrame], np.ndarray] = field(
        default=_constant_router
    )
    param_space: dict[str, FloatParamSpec] = field(init=False)

    def __post_init__(self) -> None:
        if not self.stages:
            raise ValueError("PhysicalOperator requires at least one Stage.")
        if not isinstance(self.stages[-1], AlwaysStage):
            raise ValueError("The last Stage must be an AlwaysStage.")
        # Validate: EnrichmentStages must precede all routable stages
        seen_routable = False
        for stage in self.stages:
            if not isinstance(stage, EnrichmentStage):
                seen_routable = True
            elif seen_routable:
                raise ValueError(
                    "EnrichmentStage must precede all routable stages "
                    "(ScoreStage, BinaryStage, AlwaysStage)."
                )
        if self.op_type == "FLAT_MAP" and not self.explode_col:
            raise ValueError(
                "FLAT_MAP operators must set explode_col "
                "(the intermediate list-of-dicts column used for row expansion)."
            )
        self.param_space = build_param_space(self.stages)

    def execute(
        self,
        df: pd.DataFrame,
        params: dict[str, float],
        rm,
    ) -> tuple[pd.DataFrame | None, str | None]:
        """Execute all stages with enrichment → router dispatch → cascade fallback.

        Args:
            df:     Input DataFrame. Column names must match LogicalOpSpec.bindings
                    (the Execution Engine applies user col → binding-slot rename before
                    calling execute).
            params: Flat dict containing all BO params (router_p*, cascade_t*) and
                    operator const params (e.g. 'labels' for OpTextCls).
            rm:     Resource manager. Provides rm.get(spec) → BaseResource.

        Returns:
            (result_df, None) on success.
            (None, traceback_str) if any stage raises an exception.
        """
        try:
            if len(df) == 0:
                return df.copy(), None

            # ── Step 1: EnrichmentStages — sequential, all rows ────────────────
            # Build working_df by folding each EnrichmentStage's output columns in.
            # Router will see the enriched working_df.
            working_df = df.copy()
            for stage in self.stages:
                if not isinstance(stage, EnrichmentStage):
                    break
                try:
                    out_df, _ = stage.run(working_df, params, rm)
                    for col in out_df.columns:
                        working_df[col] = out_df[col].values
                except Exception:
                    logger.warning(
                        "EnrichmentStage (%s) failed, skipping.", stage.role,
                    )

            # ── Step 2: Router — assign start stage per row ───────────────────
            routable = [s for s in self.stages if not isinstance(s, EnrichmentStage)]
            n_routable = len(routable)

            try:
                scores = self.router_fn(working_df)
            except Exception:
                # Generative router failed on real data (e.g., index misalignment
                # after bind rename). Fall back to all-cheap: send everything to
                # Stage 0 and let cascade_t handle quality.
                logger.warning(
                    "Router crashed on real data, falling back to all-Stage-0."
                )
                scores = np.ones(len(working_df))  # high score → Stage 0

            logits = [
                float(params.get(f"router_p{i}", 0.0))
                for i in range(n_routable - 1)
            ]
            start_stage = _score_to_stage(scores, logits)
            # start_stage[pos] = routable-stage index where row at position pos starts

            # ── Step 3: Cascade — execute routable stages in order ────────────
            remaining = list(range(len(working_df)))  # integer positions (0-based)
            result_parts: list[pd.DataFrame] = []
            cascade_stats: list[dict] = []

            for stage_idx, stage in enumerate(routable):
                if not remaining:
                    break  # all rows resolved, early exit

                # Rows eligible: in remaining AND routable start_stage <= stage_idx
                eligible = [pos for pos in remaining if start_stage[pos] <= stage_idx]
                if not eligible:
                    continue

                eligible_df = working_df.iloc[eligible]
                is_last = (stage_idx == n_routable - 1)

                # Optional terminal AlwaysStage: BO may bypass entirely.
                # When skipped, eligible rows are dropped (rejected) instead of
                # incurring the LLM call.
                if (
                    is_last
                    and isinstance(stage, AlwaysStage)
                    and getattr(stage, "optional", False)
                    and float(params.get("gp_skip", 0.0)) >= 0.5
                ):
                    eligible_set = set(eligible)
                    remaining = [p for p in remaining if p not in eligible_set]
                    cascade_stats.append({
                        "stage_idx": stage_idx, "role": stage.role,
                        "rows_in": len(eligible), "accepted": 0,
                        "cascaded": len(eligible), "failed": False,
                        "skipped": True,
                    })
                    continue

                try:
                    out_df, quality = stage.run(eligible_df, params, rm)
                except Exception as exc:
                    if is_last:
                        raise  # last stage failure must propagate
                    # Stage failed (e.g. missing local model resource).
                    # Cascade all eligible rows to the next stage.
                    logger.warning(
                        "Stage %d (%s) failed, cascading %d rows to next stage.\n%s",
                        stage_idx, stage.role, len(eligible), exc,
                    )
                    cascade_stats.append({
                        "stage_idx": stage_idx, "role": stage.role,
                        "rows_in": len(eligible), "accepted": 0,
                        "cascaded": len(eligible), "failed": True,
                    })
                    continue

                if stage.cascadable and not is_last:
                    cascade_t = float(params.get(f"cascade_t{stage_idx}", 0.5))
                    accepted = quality >= cascade_t  # bool[]
                    n_accepted = int(accepted.sum())

                    if accepted.any():
                        result_parts.append(out_df.iloc[accepted])

                    # Accepted rows are done; rejected rows cascade to next stage
                    accepted_positions = {
                        pos for pos, acc in zip(eligible, accepted) if acc
                    }
                    remaining = [p for p in remaining if p not in accepted_positions]

                    cascade_stats.append({
                        "stage_idx": stage_idx, "role": stage.role,
                        "rows_in": len(eligible), "accepted": n_accepted,
                        "cascaded": len(eligible) - n_accepted, "failed": False,
                    })

                else:
                    # AlwaysStage or last routable stage: accept all
                    result_parts.append(out_df)
                    eligible_set = set(eligible)
                    remaining = [p for p in remaining if p not in eligible_set]

                    cascade_stats.append({
                        "stage_idx": stage_idx, "role": stage.role,
                        "rows_in": len(eligible), "accepted": len(eligible),
                        "cascaded": 0, "failed": False,
                    })

            # Store cascade stats on the instance for report access
            self.last_cascade_stats = cascade_stats

            if not result_parts:
                return working_df.copy(), None

            result = pd.concat(result_parts).sort_index()

            # ── Step 4: FLAT_MAP explosion ─────────────────────────────────────
            # For FLAT_MAP operators, stages store results in a list-of-dicts column
            # (explode_col).  None means "no results for this row" (quality = 0.0
            # in the cascade).  Here we expand each list element into its own row
            # and normalise the dict into individual output columns.
            if self.explode_col:
                result = result.explode(self.explode_col)
                result = result[result[self.explode_col].notna()].reset_index(drop=True)
                if len(result) > 0:
                    normed = pd.json_normalize(result[self.explode_col].tolist())
                    result = result.drop(columns=[self.explode_col]).reset_index(drop=True)
                    for col in normed.columns:
                        result[col] = normed[col].values
                else:
                    # No rows produced. Return an empty DataFrame (not None) so
                    # downstream engine code can still access .columns. We keep
                    # the original input schema and drop the explode_col;
                    # output-specific columns will simply be absent, matching
                    # "zero emissions" semantics for a FLAT_MAP operator.
                    result = result.drop(columns=[self.explode_col]).reset_index(drop=True)

            return result, None

        except Exception:
            return None, traceback.format_exc()
