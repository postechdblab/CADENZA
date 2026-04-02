"""
tests/e2e/mock_lm.py
─────────────────────
MockLMAdapter — implements LLMAdapter Protocol (generate interface).

Returns a deterministic Plan JSON using a configured operator name.
The operator name must be registered in the test catalog before use.
"""
from __future__ import annotations

import json

from cadenza.adapters.types import GenerateResult, Usage


class MockLMAdapter:
    """LLMAdapter (generate interface) for use in CadenzaConfig.logical.planning_model.

    Always returns a minimal but valid Plan JSON:
        SCAN("input") → CATALOG(op_name)

    The op_name must be registered in the CadenzaCatalog used by the
    LogicalPlanner that wraps this adapter.

    Args:
        op_name : Name of the CATALOG operator node to emit.
    """

    model = "mock-lm"
    max_batch_size = 1

    def __init__(self, op_name: str) -> None:
        self.op_name = op_name

    def generate(self, batch: list, **kwargs) -> GenerateResult:
        plan = {
            "reasoning": f"Apply {self.op_name} to the input.",
            "plan": {
                "version": "cadenza_plan_v1",
                "nodes": [
                    {"id": "n0", "op": "SCAN", "table": "input"},
                    {"id": "n1", "op": "CATALOG", "name": self.op_name, "input": "n0",
                     "params": {},  # mock operator ignores bindings
                     "output_prefix": "m_"},
                ],
                "output": "n1",
            },
        }
        plan_json = json.dumps(plan)
        return GenerateResult(
            outputs=[plan_json] * len(batch),
            usage=Usage(requests=len(batch)),
            model=self.model,
        )
