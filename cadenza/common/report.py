"""
common/report.py
────────────────────────────────
PipelineReport — accumulates pipeline events and renders a single report.

Supports two output modes:
  - Plain text: human-readable, well-formatted for terminal/file viewing
  - JSON dict: machine-readable for programmatic analysis

Usage:
    report = PipelineReport("sem_filter", instruction, df)
    report.record_oracle(...)
    report.record_logical_planning(...)
    ...
    report.save("/path/to/report.txt")          # plain text
    report.save("/path/to/report.json", fmt="json")  # JSON
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


# ── Data containers ──────────────────────────────────────────────────────────

@dataclass
class OracleRecord:
    model: str = ""
    sample_size: int = 0
    total_rows: int = 0
    n_positive: int = 0
    n_negative: int = 0
    positive_ids: List[Any] = field(default_factory=list)
    latency_sec: float = 0.0


@dataclass
class SeedAttempt:
    seed_idx: int = 0
    phases: List[str] = field(default_factory=list)  # ["draft → valid"] or ["draft → ERR", "reflexion", "refine-1 → valid"]
    final_plan_summary: str = ""  # "SCAN → CATALOG(OpTextRelevance) → FILTER"
    op_params: Dict[str, Any] = field(default_factory=dict)
    success: bool = False


@dataclass
class LogicalPlanningRecord:
    model: str = ""
    b_log: int = 0
    b_ref: int = 0
    seeds: List[SeedAttempt] = field(default_factory=list)
    n_produced: int = 0
    n_llm_calls: int = 0
    latency_sec: float = 0.0


@dataclass
class RuleExplorationRecord:
    seed_candidates: List[Tuple[int, int, List[str]]] = field(default_factory=list)
    # [(seed_idx, n_candidates, [rules_fired])]
    total_candidates: int = 0


@dataclass
class PhysicalCompilationEntry:
    plan_idx: int = 0
    operator_name: str = ""
    param_space: Dict[str, str] = field(default_factory=dict)  # {name: "Float[-5,5]"}
    router_strategy: str = ""
    stages: List[str] = field(default_factory=list)  # ["ScoreStage(NLI)", "AlwaysStage(LLM)"]


@dataclass
class BOTrialRecord:
    trial_id: int = 0
    params: Dict[str, float] = field(default_factory=dict)
    quality: float = 0.0
    cost: float = 0.0
    latency: float = 0.0
    score: float = 0.0
    selected: bool = False


@dataclass
class BOPlanRecord:
    plan_idx: int = 0
    operator_name: str = ""
    trials: List[BOTrialRecord] = field(default_factory=list)
    best_trial_id: int = -1
    best_quality: float = 0.0
    best_score: float = 0.0


@dataclass
class OptimizationRecord:
    baseline_cost: float = 0.0
    baseline_latency: float = 0.0
    objective: str = "scalar"
    weights: Dict[str, float] = field(default_factory=dict)
    sampler: str = ""
    plans: List[BOPlanRecord] = field(default_factory=list)
    winner_idx: int = 0
    winner_score: float = 0.0
    total_latency_sec: float = 0.0


@dataclass
class CascadeStageStats:
    stage_idx: int = 0
    stage_role: str = ""
    rows_in: int = 0
    rows_accepted: int = 0
    rows_cascaded: int = 0


@dataclass
class ExecutionRecord:
    plan_summary: str = ""
    params: Dict[str, float] = field(default_factory=dict)
    cascade_stages: List[CascadeStageStats] = field(default_factory=list)
    total_llm_calls: int = 0
    total_rows: int = 0
    filter_in: int = 0
    filter_out: int = 0
    output_ids: List[Any] = field(default_factory=list)
    latency_sec: float = 0.0


@dataclass
class SummaryRecord:
    total_latency_sec: float = 0.0
    latency_breakdown: Dict[str, float] = field(default_factory=dict)
    output_rows: int = 0
    input_rows: int = 0
    quality_vs_oracle: Dict[str, float] = field(default_factory=dict)  # {f1, precision, recall}


# ── PipelineReport ───────────────────────────────────────────────────────────

class PipelineReport:
    """Accumulates pipeline events and renders a structured report."""

    def __init__(self, operation: str, instruction: str, input_df: pd.DataFrame) -> None:
        self.operation = operation
        self.instruction = instruction
        self.input_rows = len(input_df)
        self.input_cols = list(input_df.columns)
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.oracle: Optional[OracleRecord] = None
        self.logical: Optional[LogicalPlanningRecord] = None
        self.exploration: Optional[RuleExplorationRecord] = None
        self.compilation: List[PhysicalCompilationEntry] = []
        self.optimization: Optional[OptimizationRecord] = None
        self.execution: Optional[ExecutionRecord] = None
        self.summary: Optional[SummaryRecord] = None

    # ── Record methods ───────────────────────────────────────────────────

    def record_oracle(
        self,
        model: str,
        sample_size: int,
        total_rows: int,
        n_positive: int,
        positive_ids: List[Any],
        latency_sec: float,
    ) -> None:
        self.oracle = OracleRecord(
            model=model,
            sample_size=sample_size,
            total_rows=total_rows,
            n_positive=n_positive,
            n_negative=total_rows - n_positive,
            positive_ids=positive_ids,
            latency_sec=latency_sec,
        )

    def record_logical_planning(self, record: LogicalPlanningRecord) -> None:
        self.logical = record

    def record_rule_exploration(self, record: RuleExplorationRecord) -> None:
        self.exploration = record

    def record_compilation(self, entries: List[PhysicalCompilationEntry]) -> None:
        self.compilation = entries

    def record_optimization(self, record: OptimizationRecord) -> None:
        self.optimization = record

    def record_execution(self, record: ExecutionRecord) -> None:
        self.execution = record

    def record_summary(self, record: SummaryRecord) -> None:
        self.summary = record

    # ── Render: plain text ───────────────────────────────────────────────

    def render(self) -> str:
        W = 80
        lines: List[str] = []

        def sep(title: str, n: int) -> None:
            lines.append("")
            lines.append(f"─── {n}. {title} " + "─" * max(0, W - len(title) - 8))

        # Header
        lines.append("=" * W)
        lines.append("  CADENZA PIPELINE REPORT")
        lines.append(f"  Timestamp : {self.timestamp}")
        lines.append(f"  Operation : {self.operation}")
        lines.append(f"  Instruction: \"{self.instruction}\"")
        lines.append(f"  Input     : {self.input_rows} rows x {len(self.input_cols)} cols {self.input_cols}")
        lines.append("=" * W)

        section_num = 0

        # 1. Oracle
        if self.oracle:
            section_num += 1
            sep("ORACLE SYNTHESIS", section_num)
            o = self.oracle
            lines.append(f"  Model       : {o.model}")
            lines.append(f"  Sample      : {o.sample_size} / {o.total_rows} rows")
            lines.append(f"  Ground truth: {o.n_positive} positive, {o.n_negative} negative")
            if o.positive_ids:
                lines.append(f"  Positive IDs: {o.positive_ids}")
            lines.append(f"  Latency     : {o.latency_sec:.1f}s")

        # 2. Logical Planning
        if self.logical:
            section_num += 1
            sep("LOGICAL PLANNING", section_num)
            lp = self.logical
            lines.append(f"  Model  : {lp.model}")
            lines.append(f"  B_log  : {lp.b_log}, B_ref: {lp.b_ref}")
            lines.append("")
            for s in lp.seeds:
                status = "valid" if s.success else "FAILED"
                phases_str = " → ".join(s.phases)
                lines.append(f"  Seed {s.seed_idx} ({phases_str}):")
                if s.final_plan_summary:
                    lines.append(f"    {s.final_plan_summary}")
                if s.op_params:
                    for k, v in s.op_params.items():
                        lines.append(f"    {k}: {v}")
                lines.append("")
            lines.append(f"  Plans produced : {lp.n_produced}/{lp.b_log}")
            lines.append(f"  LLM calls      : {lp.n_llm_calls}")
            lines.append(f"  Latency        : {lp.latency_sec:.1f}s")

        # 3. Rule Exploration
        if self.exploration:
            section_num += 1
            sep("RULE EXPLORATION", section_num)
            ex = self.exploration
            for seed_idx, n_cands, rules in ex.seed_candidates:
                rules_str = ", ".join(rules) if rules else "no rules fired"
                lines.append(f"  Seed {seed_idx} → {n_cands} candidate(s) ({rules_str})")
            lines.append(f"  Total candidates: {ex.total_candidates}")

        # 4. Physical Compilation
        if self.compilation:
            section_num += 1
            sep("PHYSICAL COMPILATION", section_num)
            for entry in self.compilation:
                lines.append(f"  Plan {entry.plan_idx}: {entry.operator_name}")
                if entry.param_space:
                    ps_str = ", ".join(f"{k}: {v}" for k, v in entry.param_space.items())
                    lines.append(f"    Params : {ps_str}")
                lines.append(f"    Router : {entry.router_strategy}")
                lines.append(f"    Stages : {' → '.join(entry.stages)}")
                lines.append("")

        # 5. Bayesian Optimization
        if self.optimization:
            section_num += 1
            sep("BAYESIAN OPTIMIZATION", section_num)
            opt = self.optimization
            lines.append(f"  Baseline : MaxCost=${opt.baseline_cost:.6f}, MaxLat={opt.baseline_latency:.2f}s")
            lines.append(f"  Objective: {opt.objective} (w_q={opt.weights.get('quality', 0)}, w_c={opt.weights.get('cost', 0)}, w_l={opt.weights.get('latency', 0)})")
            lines.append(f"  Sampler  : {opt.sampler}")
            lines.append("")

            for pr in opt.plans:
                lines.append(f"  ┌─ Plan {pr.plan_idx}: {pr.operator_name} " + "─" * 40)

                # Table header
                param_names = []
                if pr.trials:
                    param_names = sorted(pr.trials[0].params.keys())
                header_parts = ["  │  trial"]
                for pn in param_names:
                    header_parts.append(f"{pn:>10s}")
                header_parts.extend([f"{'Q':>8s}", f"{'Cost($)':>10s}", f"{'Lat(s)':>8s}", f"{'Score':>8s}"])
                lines.append("".join(header_parts))

                for t in pr.trials:
                    marker = " ←" if t.selected else ""
                    row_parts = [f"  │  {t.trial_id:>5d}"]
                    for pn in param_names:
                        row_parts.append(f"{t.params.get(pn, 0):>10.3f}")
                    row_parts.extend([
                        f"{t.quality:>8.3f}",
                        f"{t.cost:>10.6f}",
                        f"{t.latency:>8.1f}",
                        f"{t.score:>8.3f}",
                    ])
                    lines.append("".join(row_parts) + marker)

                lines.append(f"  │  Best: Trial {pr.best_trial_id} (Q={pr.best_quality:.3f}, Score={pr.best_score:.3f})")
                lines.append(f"  │")

            lines.append(f"  Winner: Plan {opt.winner_idx} (Score={opt.winner_score:.3f})")
            lines.append(f"  Total BO latency: {opt.total_latency_sec:.1f}s")

        # 6. Final Execution
        if self.execution:
            section_num += 1
            sep("FINAL EXECUTION", section_num)
            ex = self.execution
            lines.append(f"  Plan   : {ex.plan_summary}")
            if ex.params:
                ps_str = ", ".join(f"{k}={v:.3f}" for k, v in ex.params.items())
                lines.append(f"  Params : {{{ps_str}}}")
            lines.append("")
            if ex.cascade_stages:
                lines.append("  Cascade breakdown:")
                for cs in ex.cascade_stages:
                    lines.append(f"    Stage {cs.stage_idx} ({cs.stage_role}): "
                                 f"{cs.rows_in} in → {cs.rows_accepted} accepted, "
                                 f"{cs.rows_cascaded} cascaded")
                lines.append(f"    Total LLM calls: {ex.total_llm_calls} / {ex.total_rows}")
            lines.append("")
            lines.append(f"  FILTER : {ex.filter_in} rows in → {ex.filter_out} rows out")
            lines.append(f"  Output IDs: {ex.output_ids}")
            lines.append(f"  Latency: {ex.latency_sec:.1f}s")

        # 7. Summary
        if self.summary:
            section_num += 1
            sep("SUMMARY", section_num)
            s = self.summary
            bd = s.latency_breakdown
            bd_str = ", ".join(f"{k}={v:.1f}s" for k, v in bd.items())
            lines.append(f"  Total latency: {s.total_latency_sec:.1f}s ({bd_str})")
            lines.append(f"  Output       : {s.output_rows} / {s.input_rows} rows kept ({100*s.output_rows/max(s.input_rows,1):.0f}%)")
            if s.quality_vs_oracle:
                q = s.quality_vs_oracle
                lines.append(f"  Quality (vs oracle GT): F1={q.get('f1',0):.3f}, "
                             f"Precision={q.get('precision',0):.3f}, "
                             f"Recall={q.get('recall',0):.3f}")

        lines.append("=" * W)
        return "\n".join(lines)

    # ── Render: JSON ─────────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        """Return report as a nested dict (JSON-serializable)."""
        from dataclasses import asdict

        d: Dict[str, Any] = {
            "operation": self.operation,
            "instruction": self.instruction,
            "input_rows": self.input_rows,
            "input_cols": self.input_cols,
            "timestamp": self.timestamp,
        }
        if self.oracle:
            d["oracle"] = asdict(self.oracle)
        if self.logical:
            d["logical_planning"] = asdict(self.logical)
        if self.exploration:
            d["rule_exploration"] = asdict(self.exploration)
        if self.compilation:
            d["compilation"] = [asdict(e) for e in self.compilation]
        if self.optimization:
            d["optimization"] = asdict(self.optimization)
        if self.execution:
            d["execution"] = asdict(self.execution)
        if self.summary:
            d["summary"] = asdict(self.summary)
        return d

    # ── Save ─────────────────────────────────────────────────────────────

    def save(self, path: str, fmt: str = "text") -> None:
        """Save report to file.

        Args:
            path: File path.
            fmt: "text" (default) or "json".
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        if fmt == "json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, default=str, ensure_ascii=False)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.render())
