"""
baselines/dyflow/dyflow.py
───────────────────────────
DyFlow baseline planner — LLM-guided iterative stage design with
operator execution, multi-objective optimization, and loop detection.

Ported from lotus/cadenza/dyflow/dyflow.py with lotus dependencies removed.
Uses cadenza-new's adapter protocol (LLMAdapter.generate) and
ResourceManager.track_cost() / CostTracker.profile().

This is an experimental baseline for comparison purposes only.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from cadenza.adapters.types import Message
from cadenza.baselines.aflow.aflow import (
    _WorkflowRunner,
    _compute_quality,
    _extract_code,
    _is_filter_like,
    _reward,
    _resolve_evaluator,
    _resolve_weights,
    _tool_index,
)
from cadenza.baselines.dyflow.operator import OperatorExecutor
from cadenza.baselines.dyflow.state import DyFlowState
from cadenza.baselines.dyflow.templates import DESIGN_STAGE_PROMPT, STAGE_JSON_SCHEMA

logger = logging.getLogger(__name__)

# =============================================================================
# JSON parsing utilities (multi-strategy, like original DyFlow)
# =============================================================================

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_XML_TAG_RE = re.compile(r"<stage_design>\s*(.*?)</stage_design>", re.DOTALL | re.IGNORECASE)


def _find_balanced_json(text: str) -> Optional[str]:
    """Find the first balanced {} block in text."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _parse_stage_json(text: str) -> Optional[Dict]:
    """Multi-strategy JSON extraction from designer LLM output."""
    if not text:
        return None

    candidates = []

    # Strategy 1: ```json ``` code block
    m = _JSON_FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1).strip())

    # Strategy 2: <stage_design> XML tag
    m = _XML_TAG_RE.search(text)
    if m:
        candidates.append(m.group(1).strip())

    # Strategy 3: balanced braces
    balanced = _find_balanced_json(text)
    if balanced:
        candidates.append(balanced)

    # Strategy 4: raw text
    candidates.append(text.strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "operators" in obj:
                return obj
        except (json.JSONDecodeError, TypeError):
            continue

    return None


def _fallback_stage(stage_idx: int) -> Dict:
    """Produce a fallback ORGANIZE_SOLUTION stage when JSON parsing fails."""
    return {
        "stage_id": f"stage_{stage_idx}",
        "stage_description": "Fallback: finalize with current best code",
        "operators": [
            {
                "operator_id": f"op_{stage_idx}_1",
                "operator_description": "Finalize the best workflow code",
                "params": {
                    "instruction_type": "ORGANIZE_SOLUTION",
                    "input_keys": ["original_problem"],
                    "output_key": f"act_final",
                    "input_usage": "Select the best workflow code produced so far",
                },
            }
        ],
    }


# =============================================================================
# DyFlow Workflow Executor (main loop)
# =============================================================================

class DyFlowWorkflowExecutor:
    """Implements Algorithm 1 from the DyFlow paper, adapted for CADENZA."""

    def __init__(
        self,
        *,
        designer_model: Any,
        executor_model: Any,
        resource_manager: Any,
        workflow_runner: _WorkflowRunner,
        wq: float,
        wc: float,
        wt: float,
        cost_scale_hint: float,
        max_stages: int = 8,
        temperature: float = 0.3,
    ) -> None:
        self.designer_model = designer_model
        self.executor_model = executor_model
        self.rm = resource_manager
        self.workflow_runner = workflow_runner
        self.max_stages = max_stages
        self.temperature = temperature
        self.wq, self.wc, self.wt = wq, wc, wt
        self.cost_scale_hint = cost_scale_hint

    def execute(self, state: DyFlowState) -> Optional[str]:
        """Main loop: Algorithm 1 + Multi-Objective extension."""
        pattern_history: List[List[str]] = []

        operator_exec = OperatorExecutor(
            executor_model=self.executor_model,
            resource_manager=self.rm,
            state=state,
            workflow_runner=self.workflow_runner,
            wq=self.wq,
            wc=self.wc,
            wt=self.wt,
            cost_scale_hint=self.cost_scale_hint,
        )

        for stage_idx in range(self.max_stages):
            logger.info("[DYFLOW] === Stage %d / %d ===", stage_idx, self.max_stages)

            # 1. Summarize previous stages
            summary = state.get_state_summary_for_designer(
                summarizer_model=self.executor_model
            )

            # 2. Design next stage
            stage_json = self._design_next_stage(
                state=state,
                summary=summary,
                stage_idx=stage_idx,
                pattern_history=pattern_history,
            )

            stage_id = stage_json.get("stage_id", f"stage_{stage_idx}")
            state.register_stage(stage_id, stage_json.get("stage_description", ""))

            logger.info(
                "[DYFLOW] Stage %s: %d operators - %s",
                stage_id,
                len(stage_json.get("operators", [])),
                stage_json.get("stage_description", ""),
            )

            # 3. Execute operators sequentially
            should_continue = True
            for op in stage_json.get("operators", []):
                op_id = op.get("operator_id", "?")
                params = op.get("params", {})
                itype = params.get("instruction_type", "DEFAULT")

                logger.info("[DYFLOW]   -> %s (%s)", op_id, itype)

                signal, result = operator_exec.execute(params)

                state.record_operator(
                    stage_id=stage_id,
                    operator_id=op_id,
                    instruction_type=itype,
                    output_key=params.get("output_key", ""),
                    result=result,
                    signal=signal,
                )

                if signal == "terminate":
                    should_continue = False
                    break
                elif signal == "error":
                    state.error_log.append({
                        "stage_id": stage_id,
                        "operator_id": op_id,
                        "error": result,
                    })

            # 4. Complete stage
            state.complete_stage(stage_id)

            # 5. Loop detection
            op_types = [
                op.get("params", {}).get("instruction_type", "")
                for op in stage_json.get("operators", [])
            ]
            pattern_history.append(op_types)

            if not should_continue:
                logger.info("[DYFLOW] Terminated at stage %d", stage_idx)
                break

        # Ensure final_answer is set
        if state.final_answer is None and state.best_code:
            state.final_answer = state.best_code

        return state.final_answer

    def _design_next_stage(
        self,
        *,
        state: DyFlowState,
        summary: str,
        stage_idx: int,
        pattern_history: List[List[str]],
    ) -> Dict:
        """Call designer LLM to generate next stage subgraph."""
        best_metrics = state.best_metrics or {}

        prompt = DESIGN_STAGE_PROMPT.format(
            problem_description=state.original_problem,
            tool_descriptions=state.tool_descriptions,
            state_summary=summary,
            json_schema=STAGE_JSON_SCHEMA,
            wq=self.wq,
            wc=self.wc,
            wt=self.wt,
            best_reward=(
                f"{state.best_reward:.4f}"
                if state.best_reward > float("-inf")
                else "N/A"
            ),
            best_q=(
                f"{best_metrics['quality']:.4f}"
                if best_metrics.get("quality") is not None
                else "N/A"
            ),
            best_c=(
                f"{best_metrics.get('cost_usd', 0):.4f}"
                if best_metrics
                else "N/A"
            ),
            best_t=(
                f"{best_metrics.get('latency_s', 0):.2f}"
                if best_metrics
                else "N/A"
            ),
            val_rows=len(self.workflow_runner.df_val),
            full_rows=len(self.workflow_runner.df_full),
        )

        # Iteration-based warnings
        if stage_idx >= 4:
            prompt += "\n\nIMPORTANT: Consider including ORGANIZE_SOLUTION to finalize."
        if stage_idx >= 6:
            prompt += (
                "\n\nCRITICAL: The workflow MUST terminate at this iteration. "
                "Include ORGANIZE_SOLUTION as the only operator."
            )

        # Pattern-based loop detection
        if len(pattern_history) >= 3:
            last3 = pattern_history[-3:]
            if all("REVIEW_SOLUTION" in types for types in last3):
                prompt += (
                    "\n\nWARNING: Last 3 stages all contained REVIEW_SOLUTION. "
                    "Change strategy or finalize."
                )

        # Reward stagnation detection
        rh = state.reward_history
        if len(rh) >= 3:
            recent = rh[-3:]
            prev_best = state.best_reward
            if all(r <= prev_best for r in recent) and prev_best > float("-inf"):
                if len(rh) > 3:
                    prompt += (
                        "\n\nWARNING: Reward has not improved for 3 consecutive stages. "
                        "Either try a fundamentally different approach or "
                        "ORGANIZE_SOLUTION to finalize with the current best."
                    )

        # Call designer LLM
        msgs = [Message(role="user", content=prompt)]
        result = self.designer_model.generate([msgs], temperature=self.temperature)
        text = result.outputs[0] or ""

        # Parse JSON
        stage_json = _parse_stage_json(text)
        if stage_json is None:
            logger.warning(
                "[DYFLOW] Failed to parse designer output. Using fallback. Output: %s",
                text[:500],
            )
            stage_json = _fallback_stage(stage_idx)

        return stage_json


# =============================================================================
# Problem description builder
# =============================================================================

def _build_problem_description(
    user_instruction: str,
    sample_df: pd.DataFrame,
    tool_catalog_json: str,
    in_cols: List[str],
    out_cols: List[str],
) -> str:
    """Build the problem description for the designer."""
    filter_like = _is_filter_like(in_cols, out_cols)

    parts = [
        f"Task: {user_instruction}",
        f"\nInput columns: {json.dumps(in_cols)}",
        f"Output columns: {json.dumps(out_cols)}",
    ]

    if filter_like:
        parts.append(
            "\nThis is a FILTER-LIKE task (input schema == output schema). "
            "The workflow should filter rows and return the same columns."
        )

    parts.append(f"\nSample data (first {len(sample_df)} rows):")
    try:
        parts.append(sample_df.to_string(max_rows=10, max_cols=10))
    except Exception:
        parts.append(str(sample_df.head(10)))

    parts.append(f"\nAvailable tools (use ONLY these exact names with rm.get()):")
    parts.append(tool_catalog_json)

    parts.append(f"\nWorkflow function signature:")
    parts.append("def workflow(df: pd.DataFrame, rm) -> pd.DataFrame:")
    parts.append('    tool = rm.get("<TOOL_NAME>")  # Use exact tool name from the catalog above')
    parts.append("    out = tool.predict_batch(pd.DataFrame(..., index=df.index))")
    parts.append("    return out  # Must be DataFrame")

    parts.append(f"\nHard rules:")
    parts.append("- No imports. No files. No network. No subprocess. No eval/exec.")
    parts.append("- Use pandas vectorized ops; DO NOT loop per-row for LLM calls.")
    parts.append("- Do NOT include comments or explanations in your code.")

    return "\n".join(parts)


# =============================================================================
# Public entry point
# =============================================================================

def _resolve_dyflow_model(config: Any, attr_path: str) -> Any:
    """Resolve a model from config, raising if not found."""
    common = getattr(config, "common", None)
    if common is not None:
        model = getattr(common, attr_path, None)
        if model is not None:
            return model

    # Fallback: try logical.planning_model
    logical = getattr(config, "logical", None)
    if logical is not None:
        model = getattr(logical, "planning_model", None)
        if model is not None:
            return model

    return None


def run_dyflow_pipeline(
    *,
    user_instruction: str,
    input_cols: List[str],
    output_cols: List[str],
    df: pd.DataFrame,
    validation_data: Optional[pd.DataFrame] = None,
    ground_truth_data: Optional[pd.DataFrame] = None,
    config: Any,
    resource_manager: Any,
    return_state: bool = False,
) -> "pd.DataFrame | Tuple[pd.DataFrame, Dict[str, Any]]":
    """
    Entry point for the DyFlow baseline planner.

    Uses LLM-guided iterative stage design: the designer LLM generates
    a sequence of operator stages, each containing operators that generate,
    test, refine, and review workflow code.

    Args:
        user_instruction: Natural language task description.
        input_cols:       Input DataFrame column names.
        output_cols:      Required output DataFrame column names.
        df:               Full input DataFrame.
        validation_data:  Optional validation subset (defaults to df).
        ground_truth_data: Optional ground truth for quality evaluation.
        config:           CadenzaConfig (or duck-typed equivalent).
        resource_manager: ResourceManager instance.

    Returns:
        Result DataFrame.
    """
    df_val = (
        validation_data
        if validation_data is not None and not validation_data.empty
        else df
    )
    df_full = df

    common = getattr(config, "common", None)

    # 1. Resolve models
    designer_model = _resolve_dyflow_model(config, "dyflow_designer_model")
    executor_model = _resolve_dyflow_model(config, "dyflow_executor_model")

    # Fallback to oracle_model or planning_model
    if designer_model is None:
        designer_model = getattr(common, "oracle_model", None) if common else None
    if executor_model is None:
        logical = getattr(config, "logical", None)
        executor_model = getattr(logical, "planning_model", None) if logical else None

    if designer_model is None:
        raise ValueError(
            "DyFlow requires a designer model. Set config.common.dyflow_designer_model, "
            "config.common.oracle_model, or config.logical.planning_model."
        )
    if executor_model is None:
        raise ValueError(
            "DyFlow requires an executor model. Set config.common.dyflow_executor_model "
            "or config.logical.planning_model."
        )

    # 2. Resolve evaluator and quality function
    qe = _resolve_evaluator(config)
    quality_fn = None
    if qe is not None and ground_truth_data is not None:
        def quality_fn_impl(out_df: pd.DataFrame) -> Tuple[Optional[float], Optional[str], Any]:
            return _compute_quality(qe, out_df, df_val, ground_truth_data)
        quality_fn = quality_fn_impl

    # 3. Build WorkflowRunner (shared with AFlow)
    workflow_runner = _WorkflowRunner(
        resource_manager=resource_manager,
        df_validation=df_val,
        df_full=df_full,
        quality_fn=quality_fn,
        input_cols=input_cols,
        required_output_cols=output_cols,
    )

    wq, wc, wt = _resolve_weights(config)
    cost_scale_hint = float(max(1, len(df_full))) / float(max(1, len(df_val)))

    # 4. Build problem description and initial state
    tool_catalog_json = workflow_runner.tools_prompt()
    sample_df = df_val.head(min(20, len(df_val)))

    problem = _build_problem_description(
        user_instruction, sample_df, tool_catalog_json, input_cols, output_cols,
    )

    state = DyFlowState(
        original_problem=problem,
        tool_descriptions=tool_catalog_json,
    )

    # Knobs
    max_stages = int(getattr(common, "dyflow_max_stages", 8)) if common else 8
    temperature = float(getattr(common, "dyflow_temperature", 0.3)) if common else 0.3

    logger.info(
        "[DYFLOW] start: val_rows=%d full_rows=%d tools=%d filter_like=%s cost_scale_hint=%.2f",
        len(df_val), len(df_full), len(workflow_runner.tools),
        str(_is_filter_like(input_cols, output_cols)), cost_scale_hint,
    )

    # 5. Execute main loop
    executor = DyFlowWorkflowExecutor(
        designer_model=designer_model,
        executor_model=executor_model,
        resource_manager=resource_manager,
        workflow_runner=workflow_runner,
        wq=wq,
        wc=wc,
        wt=wt,
        cost_scale_hint=cost_scale_hint,
        max_stages=max_stages,
        temperature=temperature,
    )

    t0 = time.perf_counter()
    with resource_manager.track_cost() as ct:
        final_code = executor.execute(state)
    total_time = time.perf_counter() - t0
    total_cost = ct.profile().total_cost_usd

    logger.info(
        "[DYFLOW] pipeline finished: stages=%d best_reward=%.4f time=%.2fs cost=%.6f",
        len(state.stages),
        state.best_reward if state.best_reward > float("-inf") else 0.0,
        total_time,
        total_cost,
    )

    # 6. Run final workflow on full data
    if final_code:
        logger.info("[DYFLOW] best code:\n%s", final_code)

        full_res = workflow_runner.run(final_code, mode="full")
        if full_res.df is not None:
            logger.info(
                "[DYFLOW] full result: rows=%d->%d cost=%.6f latency=%.3f",
                full_res.n_rows_in, full_res.n_rows_out,
                full_res.cost_usd, full_res.latency_s,
            )
            result_df = full_res.df
            if output_cols:
                missing = [c for c in output_cols if c not in result_df.columns]
                if missing:
                    logger.warning("[DYFLOW] missing output cols=%s. Returning empty.", missing)
                    result_df = df_full.iloc[:0].copy()
                else:
                    result_df = result_df[output_cols]
        else:
            logger.warning(
                "[DYFLOW] full execution failed: %s. Returning empty.",
                full_res.error[:500] if full_res.error else "unknown",
            )
            result_df = df_full.iloc[:0].copy()
    else:
        logger.warning("[DYFLOW] No final workflow produced. Returning empty.")
        result_df = df_full.iloc[:0].copy()

    if return_state:
        state_info = {
            "stages": dict(state.stages),
            "workflow_log": list(state.workflow_log),
            "error_log": list(state.error_log),
            "reward_history": list(state.reward_history),
            "best_reward": state.best_reward,
            "best_code": state.best_code,
            "final_code": final_code if final_code else None,
            "total_time": total_time,
            "total_cost": total_cost,
            "n_stages": len(state.stages),
        }
        return result_df, state_info
    return result_df
