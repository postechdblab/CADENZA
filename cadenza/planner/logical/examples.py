"""
planner/logical/examples.py
────────────────────────────────
ExamplePlan dataclass + built-in example library for Analogical Prompting.

Each ExamplePlan captures a (intent, plan) pair that represents a common
pipeline pattern. PromptBuilder includes these in the system prompt so the
LLM can learn by analogy before generating a new plan.

Exported:
    ExamplePlan
    BUILTIN_EXAMPLES   — default library covering 6 common patterns
"""
from __future__ import annotations

from dataclasses import dataclass

from cadenza.common.logical import Plan


@dataclass
class ExamplePlan:
    """One (intent → plan) example for analogical prompting.

    Attributes:
        pattern     : Short name for the pipeline pattern (e.g. "filter_and_rank").
        intent      : Natural language description of the task.
        plan        : The corresponding Plan object.
    """
    pattern: str
    intent: str
    plan: Plan

    def to_prompt_block(self) -> str:
        """Format as a prompt block: intent + plan JSON."""
        return (
            f"Pattern: {self.pattern}\n"
            f"Intent: {self.intent}\n"
            f"Plan:\n{self.plan.to_json()}"
        )


# ── Built-in example library ──────────────────────────────────────────────────

def _p(json_str: str) -> Plan:
    return Plan.from_json(json_str)


BUILTIN_EXAMPLES: list[ExamplePlan] = [

    ExamplePlan(
        pattern="filter_and_rank",
        intent="Find the top 5 most relevant documents by score",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "FILTER", "input": "n0",
                 "where": {"fn": "gt", "args": [{"col": "score"}, 0.5]}},
                {"id": "n2", "op": "TOPK", "input": "n1",
                 "by": [{"key": "score", "order": "DESC"}], "k": 5}
            ],
            "output": "n2"
        }"""),
    ),

    ExamplePlan(
        pattern="enrich_and_filter",
        intent="Classify documents by sentiment and keep only the positive ones",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "CATALOG", "name": "OpTextCls", "input": "n0",
                 "params": {"input": {"col": "text"}, "labels": ["positive", "negative"]},
                 "output_prefix": "cls_"},
                {"id": "n2", "op": "FILTER", "input": "n1",
                 "where": {"fn": "contains", "args": [{"col": "cls_label"}, "positive"]}}
            ],
            "output": "n2"
        }"""),
    ),

    ExamplePlan(
        pattern="group_and_aggregate",
        intent="Count how many documents belong to each category",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "REDUCE", "input": "n0",
                 "group_by": ["category"],
                 "measures": [{"agg": "COUNT", "input": "id", "output": "count"}]}
            ],
            "output": "n1"
        }"""),
    ),

    ExamplePlan(
        pattern="join_and_project",
        intent="Attach metadata tags to documents and return the enriched view",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "SCAN", "table": "meta"},
                {"id": "n2", "op": "JOIN", "left": "n0", "right": "n1",
                 "on": [{"left": "id", "right": "id"}], "how": "LEFT"},
                {"id": "n3", "op": "PROJECT", "input": "n2",
                 "keep": ["id", "text", "tag"]}
            ],
            "output": "n3"
        }"""),
    ),

    ExamplePlan(
        pattern="chunk_and_rank",
        intent="Split documents into chunks and return the top chunks by relevance score",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "docs"},
                {"id": "n1", "op": "FLAT_MAP", "input": "n0",
                 "emit": {"kind": "fn", "fn": "split_fixed",
                          "args": ["text", {"lit": 512}, {"lit": 0}], "as": "chunk"}},
                {"id": "n2", "op": "TOPK", "input": "n1",
                 "by": [{"key": "score", "order": "DESC"}], "k": 10}
            ],
            "output": "n2"
        }"""),
    ),

    ExamplePlan(
        pattern="multi_source_union",
        intent="Combine results from two tables into a single unified result set",
        plan=_p("""{
            "version": "cadenza_plan_v1",
            "nodes": [
                {"id": "n0", "op": "SCAN", "table": "results_a"},
                {"id": "n1", "op": "SCAN", "table": "results_b"},
                {"id": "n2", "op": "UNION",
                 "inputs": ["n0", "n1"],
                 "schema": ["id", "text", "score"],
                 "align": {
                     "n0": {"id": "id", "text": "text", "score": "score"},
                     "n1": {"id": "id", "text": "text", "score": "score"}
                 },
                 "all": false}
            ],
            "output": "n2"
        }"""),
    ),

]
