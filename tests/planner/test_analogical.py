"""
T-AN-*: Analogical Prompting tests.
"""
from __future__ import annotations

import pytest

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.planner.logical.examples import BUILTIN_EXAMPLES, ExamplePlan
from cadenza.planner.logical.prompt import PromptBuilder


@pytest.fixture
def empty_catalog() -> CadenzaCatalog:
    return CadenzaCatalog()


def _simple_plan() -> Plan:
    return Plan.from_json("""{
        "version": "cadenza_plan_v1",
        "nodes": [{"id": "n0", "op": "SCAN", "table": "docs"}],
        "output": "n0"
    }""")


# ── T-AN-01: example_library present → system prompt contains examples ────────

def test_system_prompt_contains_example_intent(empty_catalog):
    examples = [ExamplePlan(
        pattern="test_pattern",
        intent="Find top documents by score",
        plan=_simple_plan(),
    )]
    builder = PromptBuilder(empty_catalog, example_library=examples)
    system = builder.system_prompt()
    assert "Find top documents by score" in system


def test_system_prompt_contains_example_pattern(empty_catalog):
    examples = [ExamplePlan(
        pattern="filter_and_rank",
        intent="Some intent",
        plan=_simple_plan(),
    )]
    builder = PromptBuilder(empty_catalog, example_library=examples)
    system = builder.system_prompt()
    assert "filter_and_rank" in system


def test_system_prompt_contains_example_plan_json(empty_catalog):
    examples = [ExamplePlan(
        pattern="test",
        intent="Some intent",
        plan=_simple_plan(),
    )]
    builder = PromptBuilder(empty_catalog, example_library=examples)
    system = builder.system_prompt()
    assert "cadenza_plan_v1" in system


# ── T-AN-02: no example_library → no example section ─────────────────────────

def test_system_prompt_no_examples_section_when_empty(empty_catalog):
    builder = PromptBuilder(empty_catalog, example_library=[])
    system = builder.system_prompt()
    assert "## Example plans" not in system


def test_system_prompt_no_examples_section_when_none(empty_catalog):
    builder = PromptBuilder(empty_catalog, example_library=None)
    system = builder.system_prompt()
    assert "## Example plans" not in system


# ── T-AN-03: example plan JSON serializes as valid Plan ───────────────────────

def test_builtin_examples_all_valid():
    for ex in BUILTIN_EXAMPLES:
        # to_json() → from_json() round-trip must succeed
        serialized = ex.plan.to_json()
        restored = Plan.from_json(serialized)
        assert restored.output == ex.plan.output


def test_example_plan_to_prompt_block_format():
    ex = ExamplePlan(pattern="my_pattern", intent="my intent", plan=_simple_plan())
    block = ex.to_prompt_block()
    assert "my_pattern" in block
    assert "my intent" in block
    assert "cadenza_plan_v1" in block


# ── T-AN-04: multiple examples all appear independently ───────────────────────

def test_system_prompt_multiple_examples_all_listed(empty_catalog):
    examples = [
        ExamplePlan(pattern="p1", intent="intent alpha", plan=_simple_plan()),
        ExamplePlan(pattern="p2", intent="intent beta", plan=_simple_plan()),
        ExamplePlan(pattern="p3", intent="intent gamma", plan=_simple_plan()),
    ]
    builder = PromptBuilder(empty_catalog, example_library=examples)
    system = builder.system_prompt()
    assert "intent alpha" in system
    assert "intent beta" in system
    assert "intent gamma" in system


def test_builtin_examples_coverage():
    """Builtin library covers the 6 documented patterns."""
    patterns = {ex.pattern for ex in BUILTIN_EXAMPLES}
    expected = {
        "filter_and_rank",
        "enrich_and_filter",
        "group_and_aggregate",
        "join_and_project",
        "chunk_and_rank",
        "multi_source_union",
    }
    assert expected == patterns


# ── LogicalPlanner integration: example_library wired through ─────────────────

def test_planner_passes_examples_to_prompt_builder(empty_catalog):
    """LogicalPlanner with example_library → system prompt contains examples."""
    import json
    from unittest.mock import MagicMock
    from cadenza.planner.logical.logical_planner import LogicalPlanner

    valid_plan = json.dumps({
        "version": "cadenza_plan_v1",
        "nodes": [{"id": "n0", "op": "SCAN", "table": "docs"}],
        "output": "n0",
    })
    lm = MagicMock()
    lm.complete.return_value = valid_plan

    examples = [ExamplePlan(pattern="x", intent="unique_intent_xyz", plan=_simple_plan())]
    planner = LogicalPlanner(empty_catalog, lm, example_library=examples)
    planner.plan("scan docs", {"docs": ["id", "text"]})

    system_prompt_used = lm.complete.call_args[0][0]
    assert "unique_intent_xyz" in system_prompt_used
