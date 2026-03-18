"""
execution/result.py
────────────────────────────────
Result types for the execution engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd


class ExecutionError(RuntimeError):
    """Raised when plan execution fails (node-level or plan-level)."""

    def __init__(
        self,
        message: str,
        *,
        node_id: str = "",
        cause: Optional[Exception] = None,
    ) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.cause = cause


@dataclass
class NodeStat:
    """Timing and row-count statistics for one executed node."""

    node_id: str
    op: str
    rows_in: int
    rows_out: int
    wall_sec: float


@dataclass
class ExecutionResult:
    """Successful execution result."""

    output: pd.DataFrame
    stats: List[NodeStat] = field(default_factory=list)
    cascade_stats: dict = field(default_factory=dict)
    # node_id → [{"stage_idx": int, "role": str, "rows_in": int, "accepted": int, "cascaded": int}]
