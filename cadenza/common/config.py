"""
common/config.py
──────────────────────────────
CadenzaConfig — top-level configuration aggregating all sub-configs.

All model fields are typed as Optional[LLMAdapter] from cadenza.adapters.protocol.
LogicalPlanner uses its own LMAdapter (complete interface); the orchestrator
bridges via _LMAdapterBridge when constructing LogicalPlanner instances.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from cadenza.adapters.protocol import LLMAdapter
from cadenza.planner.physical.config import PhysicalConfig

PipelineBackend = Literal["cadenza", "aflow", "dyflow", "coarse"]


def _fmt_lm(obj: Any) -> str:
    if obj is None:
        return "None"
    model = getattr(obj, "model", None)
    if model:
        return f"<LLM: {model}>"
    name = getattr(obj, "__name__", None)
    if name:
        return f"<Func: {name}>"
    return str(obj)


@dataclass
class CommonConfig:
    log_path:              Optional[str]         = None
    direct_exec_threshold: int                   = 0
    oracle_model:          Optional[LLMAdapter]  = None
    sample_size:           Optional[int]         = 100
    # Pipeline backend: "cadenza" (default planner), "aflow" (MCTS code search),
    # or "dyflow" (LLM iterative code synthesis). The high-level sem_filter /
    # sem_join / sem_map APIs are unchanged; only the internal planning +
    # execution stage is swapped.
    pipeline_backend:      PipelineBackend       = "cadenza"
    # Scorer-guided oracle expansion (see _synthesize_filter_validation_data):
    #   scorer_guided_oracle — master switch. The initial validation sample
    #       is always uniform random (so the set stays a representative
    #       estimator of the workload). If that initial sample finds zero
    #       positives and this flag is True, the expansion pool is then
    #       reordered by embedding cosine similarity to the filter
    #       instruction (top-similarity first), so the search spends its
    #       extra-sample budget where positives are most likely. Ranking
    #       is plan-independent, so BO plan comparison stays fair. Silent
    #       fallback to uniform expansion when no embedding resource is
    #       available.
    scorer_guided_oracle:          bool = True
    # Adaptive expansion budget for the filter/join oracle:
    #   oracle_target_positives — keep labelling scorer-ranked rows until at
    #       least this many positives are in the sample OR oracle_max_samples
    #       has been spent. This protects BO signal on rare-positive
    #       workloads (e.g. sf=5000 Q2 with 0.1% base rate) where initial
    #       scorer-stratified 50 still yields only 1–2 positives and BO F1
    #       resolution collapses.
    #   oracle_max_samples — hard cap on total oracle calls (initial
    #       sample + expansion). Guards against degenerate workloads
    #       with few or no positives ever (the loop can't conjure
    #       positives that don't exist).
    oracle_target_positives:       int = 5
    oracle_max_samples:            int = 150
    # Early-stop threshold for adaptive expansion: if the initial uniform-
    # random sample already contains at least this many positives, BO has
    # enough Q-resolution and expansion is skipped entirely. Saves 60-90%
    # of oracle-synthesis wall-clock on dense workloads (base rate ≳ 5%)
    # where random 50 typically finds 3+ positives on its own.
    oracle_early_stop_positives:   int = 3
    # Fixed-retry expansion: if the initial random sample has fewer than
    # ``oracle_early_stop_positives`` positives, we do at most this many
    # "big-shot" retries, each of which (1) takes a scorer-ranked slice
    # of the unlabeled pool (``oracle_retry_pool_size`` rows) and (2)
    # sends its top-K to the oracle (``oracle_retry_label_budget`` rows).
    # Bounded retries avoid the earlier iterative-loop pathology where
    # we paid a SigLIP chunk pass for every 15 label oracle calls.
    oracle_retry_max_attempts:     int = 2
    oracle_retry_pool_size:        int = 500
    oracle_retry_label_budget:     int = 50
    # Oracle-skip optimisation: when True, oracle-labelled rows are
    # excluded from the plan's input buffer (saves compute) AND the
    # oracle-positive rows are unioned back into the final output
    # (short-circuits plan decisions for rows whose answer we already
    # know). Default ON because the merge usually helps — it reclaims
    # the plan's recall misses on rows the oracle already judged
    # positive. Disable per-query when the oracle is known to
    # *diverge* from benchmark gold (e.g. ecomm Q2 where NL
    # "predominantly yellow and silver" ≠ metadata intersection SQL),
    # which is detectable via low baseline F1 across systems (LOTUS
    # /PZ also ≲ 0.2): if nobody can score well, the NL predicate
    # doesn't match gold and the oracle's positives are likely FPs.
    oracle_skip_enabled:           bool = True

    def __str__(self) -> str:
        return (
            f"  [CommonConfig]\n"
            f"    - Log Path             : {self.log_path}\n"
            f"    - Direct Exec Threshold: {self.direct_exec_threshold}\n"
            f"    - Oracle Model         : {_fmt_lm(self.oracle_model)}\n"
            f"    - Sample Size          : {self.sample_size}\n"
            f"    - Pipeline Backend     : {self.pipeline_backend}\n"
            f"    - Scorer-Guided Oracle : {self.scorer_guided_oracle}\n"
        )


@dataclass
class LogicalConfig:
    planning_model: Optional[LLMAdapter] = None
    b_log:          int                  = 3
    b_ref:          int                  = 2

    def __str__(self) -> str:
        return (
            f"  [LogicalConfig]\n"
            f"    - Planning Model : {_fmt_lm(self.planning_model)}\n"
            f"    - B_log (seeds)  : {self.b_log}\n"
            f"    - B_ref (refine) : {self.b_ref}\n"
        )


@dataclass
class ExecutionConfig:
    batch_size: int = 64

    def __str__(self) -> str:
        return (
            f"  [ExecutionConfig]\n"
            f"    - Batch Size : {self.batch_size}\n"
        )


@dataclass
class CadenzaConfig:
    common:    CommonConfig   = field(default_factory=CommonConfig)
    logical:   LogicalConfig  = field(default_factory=LogicalConfig)
    physical:  PhysicalConfig = field(default_factory=PhysicalConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @classmethod
    def default(cls) -> "CadenzaConfig":
        return cls()

    def summary(self) -> str:
        return (
            "\n=== Cadenza Configuration ===\n"
            f"{self.common}"
            f"{self.logical}"
            f"{self.physical}\n"
            f"{self.execution}"
            "=============================\n"
        )
