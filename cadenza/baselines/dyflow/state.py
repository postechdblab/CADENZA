"""
baselines/dyflow/state.py
─────────────────────────
DyFlowState — memory buffer and state management for DyFlow.

Ported from lotus/cadenza/dyflow/state.py with lotus dependencies removed.
LLM calls use the cadenza adapter protocol (generate + Message).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from cadenza.adapters.types import Message
from cadenza.baselines.dyflow.templates import SUMMARIZE_STAGE_PROMPT

logger = logging.getLogger(__name__)


@dataclass
class DyFlowState:
    """Memory buffer + state management for DyFlow, adapted from the original DyFlow State."""

    original_problem: str
    stages: Dict[str, Dict] = field(default_factory=dict)
    actions: Dict[str, Dict] = field(default_factory=dict)
    workflow_log: List[Dict] = field(default_factory=list)
    stage_history: List[str] = field(default_factory=list)
    error_log: List[Dict] = field(default_factory=list)
    final_answer: Optional[str] = None
    final_status: str = "in_progress"

    # CADENZA-specific
    tool_descriptions: str = ""

    # Multi-objective tracking
    best_reward: float = float("-inf")
    best_code: Optional[str] = None
    best_metrics: Optional[Dict] = None
    reward_history: List[float] = field(default_factory=list)

    # Incremental summarization tracking
    _summarized_stage_ids: List[str] = field(default_factory=list)

    # -------------------------------------------------------------------------
    # Dot-path data access (mirrors original DyFlow state.py)
    # -------------------------------------------------------------------------

    def get_data_by_path(self, path: str) -> Any:
        """Retrieve data using dot-separated path, e.g. 'actions.act_0.content'."""
        parts = path.split(".")
        obj: Any = self
        for part in parts:
            if isinstance(obj, dict):
                obj = obj.get(part)
            elif isinstance(obj, (list, tuple)):
                try:
                    obj = obj[int(part)]
                except (ValueError, IndexError):
                    return None
            elif hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                return None
            if obj is None:
                return None
        return obj

    def set_data_by_path(self, path: str, value: Any) -> None:
        """Store data using dot-separated path. Auto-creates intermediate dicts."""
        parts = path.split(".")
        # For simple action keys like "act_0", store in actions dict
        if len(parts) == 1:
            self.actions[parts[0]] = {
                "content": value if isinstance(value, str) else json.dumps(value, default=str),
                "status": "completed",
            }
            # If value is a dict with metrics, store them separately
            if isinstance(value, dict):
                self.actions[parts[0]]["content"] = value.get("content", value.get("code", ""))
                if "metrics" in value:
                    self.actions[parts[0]]["metrics"] = value["metrics"]
                if "code" in value:
                    self.actions[parts[0]]["code"] = value["code"]
            return

        # Navigate to parent, then set
        obj: Any = self
        for part in parts[:-1]:
            if isinstance(obj, dict):
                if part not in obj:
                    obj[part] = {}
                obj = obj[part]
            elif hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                return
        last = parts[-1]
        if isinstance(obj, dict):
            obj[last] = value
        elif hasattr(obj, last):
            setattr(obj, last, value)

    # -------------------------------------------------------------------------
    # Stage management
    # -------------------------------------------------------------------------

    def register_stage(self, stage_id: str, description: str) -> None:
        self.stages[stage_id] = {
            "description": description,
            "status": "in_progress",
            "operators": [],
        }

    def complete_stage(self, stage_id: str) -> None:
        if stage_id in self.stages:
            self.stages[stage_id]["status"] = "completed"

    def record_operator(self, stage_id: str, operator_id: str,
                        instruction_type: str, output_key: str,
                        result: Any, signal: str) -> None:
        """Record an operator execution in the workflow log."""
        rec = {
            "stage_id": stage_id,
            "operator_id": operator_id,
            "instruction_type": instruction_type,
            "output_key": output_key,
            "signal": signal,
        }
        self.workflow_log.append(rec)

        if stage_id in self.stages:
            self.stages[stage_id]["operators"].append(rec)

    # -------------------------------------------------------------------------
    # Summarizer (incremental)
    # -------------------------------------------------------------------------

    def get_state_summary_for_designer(self, summarizer_model: Any) -> str:
        """Build incremental summary of all completed stages for the designer."""
        new_stage_ids = [
            sid for sid in self.stages
            if sid not in self._summarized_stage_ids
            and self.stages[sid]["status"] == "completed"
        ]

        for sid in new_stage_ids:
            raw_info = self._build_stage_raw_info(sid)
            if summarizer_model is not None:
                summary = self._summarize_with_llm(summarizer_model, raw_info)
            else:
                summary = raw_info
            self.stage_history.append(summary)
            self._summarized_stage_ids.append(sid)

        if not self.stage_history:
            return "(No previous stages)"

        parts = []
        for i, summary in enumerate(self.stage_history):
            parts.append(f"Stage {i}:\n{summary}")
        return "\n\n".join(parts)

    def _build_stage_raw_info(self, stage_id: str) -> str:
        """Build raw info string for a single stage."""
        stage = self.stages.get(stage_id, {})
        lines = [f"Stage: {stage_id} - {stage.get('description', '')}"]

        for op_rec in stage.get("operators", []):
            op_id = op_rec.get("operator_id", "?")
            itype = op_rec.get("instruction_type", "?")
            out_key = op_rec.get("output_key", "?")

            lines.append(f"\n  Operator: {op_id} ({itype}) -> {out_key}")

            action = self.actions.get(out_key, {})
            content = action.get("content", "")
            metrics = action.get("metrics")

            if metrics:
                lines.append(f"  Metrics: {json.dumps(metrics, indent=2, default=str)}")
            elif content:
                snippet = str(content)[:500]
                lines.append(f"  Output: {snippet}")

        stage_errors = [e for e in self.error_log if e.get("stage_id") == stage_id]
        for err in stage_errors:
            lines.append(f"  ERROR [{err.get('operator_id', '?')}]: {str(err.get('error', ''))[:200]}")

        return "\n".join(lines)

    def _summarize_with_llm(self, model: Any, raw_info: str) -> str:
        """Use LLM to create a concise summary of stage execution."""
        prompt = SUMMARIZE_STAGE_PROMPT.format(stage_raw_info=raw_info)
        msgs = [Message(role="user", content=prompt)]
        try:
            result = model.generate([msgs], temperature=0.0)
            return (result.outputs[0] or "").strip()
        except Exception as e:
            logger.warning("[DYFLOW] Summarizer LLM call failed: %s. Using raw info.", e)
            return raw_info
