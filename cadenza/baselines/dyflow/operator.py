"""
baselines/dyflow/operator.py
─────────────────────────────
OperatorExecutor — executes individual operators within a DyFlow stage.

Ported from lotus/cadenza/dyflow/operator.py with lotus dependencies removed.
LLM calls use the cadenza adapter protocol (generate + Message).
"""
from __future__ import annotations

import json
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from cadenza.adapters.types import Message
from cadenza.baselines.aflow.aflow import (
    ExecResult,
    _WorkflowRunner,
    _extract_code,
    _reward,
)
from cadenza.baselines.dyflow.state import DyFlowState
from cadenza.baselines.dyflow.templates import OPERATOR_PROMPTS

logger = logging.getLogger(__name__)


def _snip(s: Optional[str], n: int = 200) -> str:
    if not s:
        return ""
    s = str(s).replace("\n", " ")
    return (s[:n] + "...") if len(s) > n else s


class OperatorExecutor:
    """Executes individual operators within a DyFlow stage."""

    def __init__(
        self,
        *,
        executor_model: Any,
        resource_manager: Any,
        state: DyFlowState,
        workflow_runner: _WorkflowRunner,
        wq: float,
        wc: float,
        wt: float,
        cost_scale_hint: float,
        ensemble_n: int = 5,
    ) -> None:
        self.model = executor_model
        self.rm = resource_manager
        self.state = state
        self.workflow_runner = workflow_runner
        self.wq, self.wc, self.wt = wq, wc, wt
        self.cost_scale_hint = cost_scale_hint
        self.ensemble_n = ensemble_n

    def execute(self, params: Dict) -> Tuple[str, str]:
        """
        Execute a single operator.
        Returns: (signal, result_text)
            signal: "next" | "terminate" | "error"
        """
        instruction_type = params.get("instruction_type", "DEFAULT")
        input_keys = params.get("input_keys", [])
        output_key = params.get("output_key", "")
        input_usage = params.get("input_usage", "")

        try:
            context = self._build_context(input_keys)
            guidance = input_usage

            if instruction_type == "TEST_CODE":
                return self._execute_test_code(context, output_key)
            elif instruction_type == "SELF_CONSISTENCY_ENSEMBLE":
                return self._execute_ensemble(context, guidance, output_key)
            elif instruction_type == "ORGANIZE_SOLUTION":
                return self._execute_organize(context, guidance, output_key)
            else:
                result = self._call_llm(instruction_type, context, guidance)
                self.state.set_data_by_path(output_key, result)
                return "next", _snip(result, 300)

        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            logger.warning("[DYFLOW] Operator %s failed: %s", instruction_type, err_msg)
            self.state.set_data_by_path(output_key, f"ERROR: {err_msg}")
            return "error", err_msg

    # -------------------------------------------------------------------------
    # Core operator implementations
    # -------------------------------------------------------------------------

    def _execute_test_code(self, context: str, output_key: str) -> Tuple[str, str]:
        """Execute workflow on validation data using _WorkflowRunner."""
        code = self._get_latest_code_from_context(context)
        if not code:
            err = "No workflow code found in context"
            self.state.set_data_by_path(output_key, {"code": "", "metrics": {"error": err}})
            return "error", err

        logger.warning("[DYFLOW] TEST_CODE extracted code (len=%d):\n%s", len(code), code[:800])
        result = self.workflow_runner.run(code, mode="validation")

        reward_val = _reward(
            result, wq=self.wq, wc=self.wc, wt=self.wt,
            cost_scale_hint=self.cost_scale_hint,
        )

        metrics = {
            "quality": result.quality,
            "cost_usd": result.cost_usd,
            "latency_s": result.latency_s,
            "reward": reward_val,
            "success": result.success,
            "error": _snip(result.error, 200) if result.error else None,
            "rows_in": result.n_rows_in,
            "rows_out": result.n_rows_out,
            "scaled_cost_estimate": round(result.cost_usd * self.cost_scale_hint, 6),
        }

        self.state.set_data_by_path(output_key, {
            "code": code,
            "metrics": metrics,
        })

        # Track best reward
        if result.success and reward_val > self.state.best_reward:
            self.state.best_reward = reward_val
            self.state.best_code = code
            self.state.best_metrics = metrics
            logger.info(
                "[DYFLOW] New best: reward=%.4f q=%s cost=%.6f t=%.3f rows=%d->%d",
                reward_val,
                f"{result.quality:.4f}" if result.quality is not None else "None",
                result.cost_usd, result.latency_s,
                result.n_rows_in, result.n_rows_out,
            )

        # Record in reward history
        self.state.reward_history.append(reward_val if result.success else float("-inf"))

        metrics_str = json.dumps(metrics, indent=2, default=str)
        logger.info("[DYFLOW] TEST_CODE: %s", _snip(metrics_str, 400))
        return "next", metrics_str

    def _execute_organize(self, context: str, guidance: str, output_key: str) -> Tuple[str, str]:
        """Finalize the best workflow code."""
        if self.state.best_code:
            self.state.final_answer = self.state.best_code
        else:
            # No tested code yet; try to generate from LLM
            result = self._call_llm("ORGANIZE_SOLUTION", context, guidance)
            code = _extract_code(result)
            self.state.final_answer = code if code else result
        self.state.final_status = "completed"
        self.state.set_data_by_path(output_key, self.state.final_answer)
        return "terminate", _snip(self.state.final_answer, 300)

    def _execute_ensemble(self, context: str, guidance: str, output_key: str) -> Tuple[str, str]:
        """Generate N workflow variants in parallel, test each, select best by reward."""
        n = self.ensemble_n

        def _generate_one(idx: int) -> str:
            prompt = OPERATOR_PROMPTS["SELF_CONSISTENCY_ENSEMBLE"].format(
                context=context, guidance=f"{guidance}\nYou are variant #{idx+1} of {n}."
            )
            msgs = [Message(role="user", content=prompt)]
            result = self.model.generate([msgs], temperature=0.7)
            return _extract_code(result.outputs[0] or "")

        # Generate N variants in parallel
        codes: List[str] = []
        with ThreadPoolExecutor(max_workers=min(n, 4)) as pool:
            futures = {pool.submit(_generate_one, i): i for i in range(n)}
            for fut in as_completed(futures):
                try:
                    code = fut.result()
                    if code:
                        codes.append(code)
                except Exception as e:
                    logger.warning("[DYFLOW] Ensemble variant failed: %s", e)

        if not codes:
            self.state.set_data_by_path(output_key, "ERROR: All ensemble variants failed")
            return "error", "All ensemble variants failed"

        # Test each variant
        best_code = codes[0]
        best_reward = float("-inf")
        best_metrics = None

        for code in codes:
            result = self.workflow_runner.run(code, mode="validation")
            reward_val = _reward(
                result, wq=self.wq, wc=self.wc, wt=self.wt,
                cost_scale_hint=self.cost_scale_hint,
            )
            if result.success and reward_val > best_reward:
                best_reward = reward_val
                best_code = code
                best_metrics = {
                    "quality": result.quality,
                    "cost_usd": result.cost_usd,
                    "latency_s": result.latency_s,
                    "reward": reward_val,
                    "success": True,
                    "rows_in": result.n_rows_in,
                    "rows_out": result.n_rows_out,
                    "scaled_cost_estimate": round(result.cost_usd * self.cost_scale_hint, 6),
                }

        self.state.set_data_by_path(output_key, {
            "code": best_code,
            "metrics": best_metrics or {"error": "No successful variant"},
        })

        # Update global best
        if best_metrics and best_reward > self.state.best_reward:
            self.state.best_reward = best_reward
            self.state.best_code = best_code
            self.state.best_metrics = best_metrics

        self.state.reward_history.append(best_reward)

        summary = f"Ensemble: {len(codes)} variants tested, best reward={best_reward:.4f}"
        logger.info("[DYFLOW] %s", summary)
        return "next", summary

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _build_context(self, input_keys: List[str]) -> str:
        """Build context string from input keys."""
        parts = []
        for key in input_keys:
            if key == "original_problem":
                value = self.state.original_problem
            else:
                content = self.state.get_data_by_path(f"actions.{key}.content")
                code = self.state.get_data_by_path(f"actions.{key}.code")
                metrics = self.state.get_data_by_path(f"actions.{key}.metrics")

                value_parts = []
                if code:
                    value_parts.append(str(code))
                elif content:
                    value_parts.append(str(content))
                if metrics:
                    value_parts.append(f"\nMetrics:\n{json.dumps(metrics, indent=2, default=str)}")
                value = "\n".join(value_parts) if value_parts else "(no data)"

            parts.append(f"{key}'s Context:\n{value}\n")
        return "\n".join(parts)

    def _call_llm(self, instruction_type: str, context: str, guidance: str) -> str:
        """Call executor LLM with the appropriate prompt template."""
        template = OPERATOR_PROMPTS.get(instruction_type, OPERATOR_PROMPTS["DEFAULT"])
        prompt = template.format(context=context, guidance=guidance)
        msgs = [Message(role="user", content=prompt)]
        result = self.model.generate([msgs], temperature=0.001)
        return result.outputs[0] or ""

    def _get_latest_code_from_context(self, context: str) -> str:
        """Extract the most recent workflow code from context or state."""
        # First try: search actions in reverse order (most reliable source)
        act_keys = sorted(self.state.actions.keys(), reverse=True)
        for key in act_keys:
            action = self.state.actions[key]
            c = action.get("code")
            if c and "def workflow" in c:
                return _extract_code(c)
            c = action.get("content", "")
            extracted = _extract_code(str(c))
            if extracted and "def workflow" in extracted:
                return extracted

        # Fallback: try extracting from context text, but only the code block
        # Context contains metadata like "act_1's Context:" which must be stripped
        if "def workflow" in context:
            import re
            # Find the def workflow block
            match = re.search(r"(def workflow\b.*)", context, re.DOTALL)
            if match:
                code = match.group(1).strip()
                return _extract_code(code) if code else ""

        return ""
