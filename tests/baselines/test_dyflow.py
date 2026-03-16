"""
T-DF-*: DyFlow baseline planner tests.

These test the core DyFlow components in isolation (no real LLM calls).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pytest

from cadenza.adapters.types import GenerateResult, Message, Usage
from cadenza.baselines.dyflow.dyflow import (
    DyFlowWorkflowExecutor,
    _build_problem_description,
    _fallback_stage,
    _find_balanced_json,
    _parse_stage_json,
    run_dyflow_pipeline,
)
from cadenza.baselines.dyflow.operator import OperatorExecutor, _snip
from cadenza.baselines.dyflow.state import DyFlowState
from cadenza.baselines.dyflow.templates import (
    DESIGN_STAGE_PROMPT,
    OPERATOR_PROMPTS,
    STAGE_JSON_SCHEMA,
    SUMMARIZE_STAGE_PROMPT,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _mock_llm(responses: List[str]):
    """Create a mock LLM adapter that returns predetermined responses."""
    call_count = 0

    class MockLLM:
        model = "mock-model"
        max_batch_size = 16

        def generate(self, batch, **kwargs):
            nonlocal call_count
            idx = min(call_count, len(responses) - 1)
            call_count += 1
            return GenerateResult(
                outputs=[responses[idx]] * len(batch),
                usage=Usage(requests=len(batch)),
                model=self.model,
            )

    return MockLLM()


class _MockResource:
    base_description = "A test resource"

    class input_schema:
        model_fields = {"text": None}

    class output_schema:
        model_fields = {"label": None, "score": None}

    def predict_batch(self, df):
        df = df.copy()
        df["label"] = "pos"
        df["score"] = 0.9
        return df


class _MockResourceManager:
    def __init__(self):
        self._registry = {"MockTool": _MockResource()}
        self._usage_snapshot = {}

    def get(self, name):
        if name in self._registry:
            return self._registry[name]
        raise KeyError(f"Resource '{name}' not found")

    def track_cost(self, **kwargs):
        return _NullCostTracker()

    def get_global_usage_snapshot(self):
        return self._usage_snapshot


class _NullCostTracker:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def profile(self):
        @dataclass
        class _Profile:
            total_cost_usd: float = 0.0
            api_cost_usd: float = 0.0
        return _Profile()


# ── T-DF-01: _find_balanced_json ─────────────────────────────────────────────

def test_df01_find_balanced_json():
    text = 'Some text {"a": 1, "b": {"c": 2}} more text'
    result = _find_balanced_json(text)
    assert result is not None
    assert json.loads(result) == {"a": 1, "b": {"c": 2}}


def test_df01b_no_json():
    assert _find_balanced_json("no json here") is None


# ── T-DF-02: _parse_stage_json ───────────────────────────────────────────────

def test_df02_parse_fenced_json():
    text = '```json\n{"stage_id": "s0", "operators": []}\n```'
    result = _parse_stage_json(text)
    assert result is not None
    assert result["stage_id"] == "s0"


def test_df02b_parse_xml_tag():
    text = '<stage_design>{"stage_id": "s1", "operators": [{"x": 1}]}</stage_design>'
    result = _parse_stage_json(text)
    assert result is not None
    assert result["stage_id"] == "s1"


def test_df02c_parse_balanced():
    text = 'Here is the stage: {"stage_id": "s2", "operators": []} end.'
    result = _parse_stage_json(text)
    assert result is not None


def test_df02d_parse_invalid():
    assert _parse_stage_json("not json at all") is None
    assert _parse_stage_json("") is None
    assert _parse_stage_json(None) is None


# ── T-DF-03: _fallback_stage ────────────────────────────────────────────────

def test_df03_fallback_stage():
    stage = _fallback_stage(3)
    assert stage["stage_id"] == "stage_3"
    assert len(stage["operators"]) == 1
    assert stage["operators"][0]["params"]["instruction_type"] == "ORGANIZE_SOLUTION"


# ── T-DF-04: DyFlowState basics ─────────────────────────────────────────────

def test_df04_state_register_stage():
    state = DyFlowState(original_problem="test")
    state.register_stage("s0", "First stage")
    assert "s0" in state.stages
    assert state.stages["s0"]["status"] == "in_progress"


def test_df04b_state_complete_stage():
    state = DyFlowState(original_problem="test")
    state.register_stage("s0", "First stage")
    state.complete_stage("s0")
    assert state.stages["s0"]["status"] == "completed"


def test_df04c_state_record_operator():
    state = DyFlowState(original_problem="test")
    state.register_stage("s0", "desc")
    state.record_operator("s0", "op_0_1", "GENERATE_ANSWER", "act_0", "result", "next")
    assert len(state.workflow_log) == 1
    assert state.stages["s0"]["operators"][0]["instruction_type"] == "GENERATE_ANSWER"


# ── T-DF-05: DyFlowState dot-path access ────────────────────────────────────

def test_df05_set_get_data():
    state = DyFlowState(original_problem="test")
    state.set_data_by_path("act_0", "hello world")
    assert state.get_data_by_path("actions.act_0.content") == "hello world"


def test_df05b_set_dict_with_code():
    state = DyFlowState(original_problem="test")
    state.set_data_by_path("act_1", {"code": "def workflow(df, rm): return df", "metrics": {"quality": 0.9}})
    assert state.get_data_by_path("actions.act_1.code") == "def workflow(df, rm): return df"
    assert state.get_data_by_path("actions.act_1.metrics") == {"quality": 0.9}


def test_df05c_get_original_problem():
    state = DyFlowState(original_problem="my task")
    assert state.get_data_by_path("original_problem") == "my task"


# ── T-DF-06: DyFlowState summarizer ─────────────────────────────────────────

def test_df06_summary_no_stages():
    state = DyFlowState(original_problem="test")
    summary = state.get_state_summary_for_designer(summarizer_model=None)
    assert "No previous stages" in summary


def test_df06b_summary_with_completed_stage():
    state = DyFlowState(original_problem="test")
    state.register_stage("s0", "First stage")
    state.complete_stage("s0")
    # Use None model (raw info fallback)
    summary = state.get_state_summary_for_designer(summarizer_model=None)
    assert "s0" in summary
    assert "Stage 0" in summary


def test_df06c_summary_with_llm():
    state = DyFlowState(original_problem="test")
    state.register_stage("s0", "First stage")
    state.complete_stage("s0")

    llm = _mock_llm(["Stage 0 summary: did some work"])
    summary = state.get_state_summary_for_designer(summarizer_model=llm)
    assert "Stage 0" in summary


# ── T-DF-07: _snip ──────────────────────────────────────────────────────────

def test_df07_snip():
    assert _snip("short", 100) == "short"
    assert _snip("a" * 300, 200).endswith("...")
    assert len(_snip("a" * 300, 200)) == 203  # 200 + "..."
    assert _snip(None) == ""


# ── T-DF-08: _build_problem_description ──────────────────────────────────────

def test_df08_build_problem():
    df = pd.DataFrame({"text": ["hello", "world"]})
    desc = _build_problem_description(
        "classify text", df, '{"MockTool": {}}', ["text"], ["text", "label"],
    )
    assert "classify text" in desc
    assert "MockTool" in desc
    assert "text" in desc


def test_df08b_filter_like():
    df = pd.DataFrame({"text": ["hello"]})
    desc = _build_problem_description(
        "filter", df, "{}", ["text"], ["text"],
    )
    assert "FILTER-LIKE" in desc


# ── T-DF-09: OperatorExecutor._build_context ────────────────────────────────

def test_df09_build_context():
    from cadenza.baselines.aflow.aflow import _WorkflowRunner

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )

    state = DyFlowState(original_problem="test problem")
    state.set_data_by_path("act_0", "some previous result")

    exec_ = OperatorExecutor(
        executor_model=_mock_llm(["x"]),
        resource_manager=rm, state=state, workflow_runner=runner,
        wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0,
    )

    ctx = exec_._build_context(["original_problem", "act_0"])
    assert "test problem" in ctx
    assert "some previous result" in ctx


# ── T-DF-10: OperatorExecutor TEST_CODE ──────────────────────────────────────

def test_df10_test_code_success():
    from cadenza.baselines.aflow.aflow import _WorkflowRunner

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a", "b"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )

    state = DyFlowState(original_problem="test")
    code = 'def workflow(df, rm):\n    return df[["text"]]'
    state.set_data_by_path("act_0", {"code": code})

    exec_ = OperatorExecutor(
        executor_model=_mock_llm(["x"]),
        resource_manager=rm, state=state, workflow_runner=runner,
        wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0,
    )

    signal, result = exec_._execute_test_code(code, "act_test")
    assert signal == "next"
    assert state.best_code is not None


def test_df10b_test_code_no_code():
    from cadenza.baselines.aflow.aflow import _WorkflowRunner

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )

    state = DyFlowState(original_problem="test")
    exec_ = OperatorExecutor(
        executor_model=_mock_llm(["x"]),
        resource_manager=rm, state=state, workflow_runner=runner,
        wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0,
    )

    signal, result = exec_._execute_test_code("no code here", "act_test")
    assert signal == "error"


# ── T-DF-11: OperatorExecutor ORGANIZE_SOLUTION ─────────────────────────────

def test_df11_organize_with_best_code():
    from cadenza.baselines.aflow.aflow import _WorkflowRunner

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )

    state = DyFlowState(original_problem="test")
    state.best_code = 'def workflow(df, rm):\n    return df[["text"]]'

    exec_ = OperatorExecutor(
        executor_model=_mock_llm(["x"]),
        resource_manager=rm, state=state, workflow_runner=runner,
        wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0,
    )

    signal, _ = exec_._execute_organize("ctx", "guidance", "act_final")
    assert signal == "terminate"
    assert state.final_answer == state.best_code
    assert state.final_status == "completed"


# ── T-DF-12: Templates are non-empty ────────────────────────────────────────

def test_df12_templates():
    assert len(DESIGN_STAGE_PROMPT) > 100
    assert len(STAGE_JSON_SCHEMA) > 10
    assert len(SUMMARIZE_STAGE_PROMPT) > 50
    for key in ["DECOMPOSE_PROBLEM", "GENERATE_PLAN", "GENERATE_ANSWER",
                 "REFINE_ANSWER", "REVIEW_SOLUTION", "SELF_CONSISTENCY_ENSEMBLE",
                 "TEST_CODE", "ORGANIZE_SOLUTION", "DEFAULT"]:
        assert key in OPERATOR_PROMPTS
        assert len(OPERATOR_PROMPTS[key]) > 10


# ── T-DF-13: run_dyflow_pipeline smoke test ─────────────────────────────────

def test_df13_run_dyflow_pipeline_smoke():
    """Smoke test: run the full pipeline with mock LLMs.

    The designer returns an ORGANIZE_SOLUTION stage on the first call,
    and the executor LLM generates a trivial workflow.
    """
    # Designer returns a stage that immediately organizes (terminates)
    organize_stage = json.dumps({
        "stage_id": "stage_0",
        "stage_description": "Finalize immediately",
        "operators": [{
            "operator_id": "op_0_1",
            "operator_description": "Finalize",
            "params": {
                "instruction_type": "ORGANIZE_SOLUTION",
                "input_keys": ["original_problem"],
                "output_key": "act_final",
                "input_usage": "Finalize",
            },
        }],
    })

    simple_code = 'def workflow(df, rm):\n    return df[["text"]]'

    designer_llm = _mock_llm([organize_stage] * 10)
    executor_llm = _mock_llm([simple_code] * 10)

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["hello", "world"]})

    class _Config:
        class logical:
            planning_model = executor_llm
        class common:
            dyflow_designer_model = designer_llm
            dyflow_executor_model = executor_llm
            oracle_model = None
            dyflow_max_stages = 3
            dyflow_temperature = 0.0

    result = run_dyflow_pipeline(
        user_instruction="return text",
        input_cols=["text"],
        output_cols=["text"],
        df=df,
        config=_Config(),
        resource_manager=rm,
    )

    assert isinstance(result, pd.DataFrame)
    assert "text" in result.columns


# ── T-DF-14: run_dyflow_pipeline raises without models ──────────────────────

def test_df14_no_designer_raises():
    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["hello"]})

    class _Config:
        class logical:
            planning_model = None
        class common:
            dyflow_designer_model = None
            dyflow_executor_model = None
            oracle_model = None

    with pytest.raises(ValueError, match="designer"):
        run_dyflow_pipeline(
            user_instruction="test",
            input_cols=["text"],
            output_cols=["text"],
            df=df,
            config=_Config(),
            resource_manager=rm,
        )


# ── T-DF-15: DyFlowWorkflowExecutor terminates on ORGANIZE_SOLUTION ─────────

def test_df15_executor_terminates():
    from cadenza.baselines.aflow.aflow import _WorkflowRunner

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a", "b"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )

    state = DyFlowState(
        original_problem="test",
        tool_descriptions="{}",
    )
    state.best_code = 'def workflow(df, rm):\n    return df[["text"]]'

    organize_stage = json.dumps({
        "stage_id": "stage_0",
        "stage_description": "Finalize",
        "operators": [{
            "operator_id": "op_0_1",
            "operator_description": "Finalize",
            "params": {
                "instruction_type": "ORGANIZE_SOLUTION",
                "input_keys": ["original_problem"],
                "output_key": "act_final",
                "input_usage": "Finalize",
            },
        }],
    })

    designer_llm = _mock_llm([organize_stage])
    executor_llm = _mock_llm(["summary text"])

    executor = DyFlowWorkflowExecutor(
        designer_model=designer_llm,
        executor_model=executor_llm,
        resource_manager=rm,
        workflow_runner=runner,
        wq=1, wc=0.4, wt=0.3,
        cost_scale_hint=1.0,
        max_stages=5,
    )

    final = executor.execute(state)
    assert final == state.best_code
    assert state.final_status == "completed"
    # Should have only 1 stage (terminated immediately)
    assert len(state.stages) == 1
