"""
T-AF-*: AFlow baseline planner tests.

These test the core AFlow components in isolation (no real LLM calls).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from cadenza.adapters.types import GenerateResult, Message, Usage
from cadenza.baselines.aflow.aflow import (
    ExecResult,
    _AFlowOptimizer,
    _AflowDumper,
    _ConvergenceChecker,
    _ExperienceStore,
    _TracingResourceManager,
    _TracingTool,
    _WorkflowRunner,
    _basic_code_safety_check,
    _code_sig,
    _compile_workflow,
    _compute_quality,
    _extract_code,
    _is_filter_like,
    _maybe_apply_keep_column,
    _normalize_code_for_sig,
    _pick_numeric_from_result,
    _reward,
    _call_planner,
    _tool_index,
    run_aflow_pipeline,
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
    """Fake resource for tool catalog testing."""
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
    """Fake ResourceManager with a single tool."""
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
    """No-op cost tracker for tests."""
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


# ── T-AF-01: _extract_code strips fences ─────────────────────────────────────

def test_af01_extract_code_strips_fences():
    raw = '```python\ndef workflow(df, rm):\n    return df\n```'
    assert "def workflow" in _extract_code(raw)
    assert "```" not in _extract_code(raw)


def test_af01b_extract_code_raw():
    raw = "def workflow(df, rm):\n    return df"
    assert _extract_code(raw) == raw.strip()


# ── T-AF-02: _code_sig detects identical code ────────────────────────────────

def test_af02_code_sig_identical():
    code = "def workflow(df, rm):\n    return df\n"
    assert _code_sig(code) == _code_sig(code)


def test_af02b_code_sig_ignores_nonce():
    code1 = "def workflow(df, rm):\n    return df\n# mutation_nonce: 123\n"
    code2 = "def workflow(df, rm):\n    return df\n# mutation_nonce: 456\n"
    assert _code_sig(code1) == _code_sig(code2)


def test_af02c_code_sig_different():
    code1 = "def workflow(df, rm):\n    return df\n"
    code2 = "def workflow(df, rm):\n    return df.head(1)\n"
    assert _code_sig(code1) != _code_sig(code2)


# ── T-AF-03: _basic_code_safety_check ────────────────────────────────────────

def test_af03_safety_blocks_import():
    with pytest.raises(ValueError, match="Unsafe"):
        _basic_code_safety_check("import os")


def test_af03b_safety_blocks_exec():
    with pytest.raises(ValueError, match="Unsafe"):
        _basic_code_safety_check("exec('print(1)')")


def test_af03c_safety_allows_clean_code():
    _basic_code_safety_check("def workflow(df, rm):\n    return df")


# ── T-AF-04: _compile_workflow ────────────────────────────────────────────────

def test_af04_compile_workflow():
    code = "def workflow(df, rm):\n    return df"
    wf = _compile_workflow(code)
    assert callable(wf)


def test_af04b_compile_empty_raises():
    with pytest.raises(ValueError, match="Empty"):
        _compile_workflow("")


def test_af04c_compile_no_workflow_raises():
    with pytest.raises(ValueError, match="workflow"):
        _compile_workflow("def foo(x):\n    return x")


# ── T-AF-05: _is_filter_like ─────────────────────────────────────────────────

def test_af05_filter_like():
    assert _is_filter_like(["a", "b"], ["a", "b"]) is True
    assert _is_filter_like(["a", "b"], ["a", "b", "c"]) is False
    assert _is_filter_like([], []) is True


# ── T-AF-06: _maybe_apply_keep_column ────────────────────────────────────────

def test_af06_apply_keep_bool():
    df = pd.DataFrame({"x": [1, 2, 3], "_keep": [True, False, True]})
    out = _maybe_apply_keep_column(df, input_cols=["x"], output_cols=["x"])
    assert list(out["x"]) == [1, 3]


def test_af06b_apply_keep_string():
    df = pd.DataFrame({"x": [1, 2, 3], "_keep": ["true", "false", "yes"]})
    out = _maybe_apply_keep_column(df, input_cols=["x"], output_cols=["x"])
    assert list(out["x"]) == [1, 3]


def test_af06c_no_keep_col():
    df = pd.DataFrame({"x": [1, 2, 3]})
    out = _maybe_apply_keep_column(df, input_cols=["x"], output_cols=["x"])
    assert len(out) == 3  # unchanged


# ── T-AF-07: _reward ─────────────────────────────────────────────────────────

def test_af07_reward_failed():
    res = ExecResult(df=None, cost_usd=0, latency_s=0, quality=None, success=False)
    v = _reward(res, wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0)
    assert v == -1e12


def test_af07b_reward_success():
    res = ExecResult(
        df=pd.DataFrame(), cost_usd=0.01, latency_s=1.0,
        quality=0.85, success=True, n_rows_in=10, n_rows_out=5,
    )
    v = _reward(res, wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0)
    assert v > 0


def test_af07c_reward_higher_quality_better():
    res_high = ExecResult(df=pd.DataFrame(), cost_usd=0.01, latency_s=1.0, quality=0.95, success=True)
    res_low = ExecResult(df=pd.DataFrame(), cost_usd=0.01, latency_s=1.0, quality=0.50, success=True)
    v_high = _reward(res_high, wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0)
    v_low = _reward(res_low, wq=1, wc=0.4, wt=0.3, cost_scale_hint=1.0)
    assert v_high > v_low


# ── T-AF-08: _pick_numeric_from_result ────────────────────────────────────────

def test_af08_pick_numeric():
    assert _pick_numeric_from_result(0.5) == 0.5
    assert _pick_numeric_from_result({"quality": 0.8}) == 0.8
    assert _pick_numeric_from_result({"f1": 0.7, "extra": "x"}) == 0.7
    assert _pick_numeric_from_result(None) is None
    assert _pick_numeric_from_result([0.9, 0.1]) == 0.9


# ── T-AF-09: _tool_index ─────────────────────────────────────────────────────

def test_af09_tool_index():
    rm = _MockResourceManager()
    tools = _tool_index(rm)
    assert "MockTool" in tools
    assert tools["MockTool"]["inputs"] == ["text"]
    assert tools["MockTool"]["outputs"] == ["label", "score"]


# ── T-AF-10: _call_planner uses adapter protocol ─────────────────────────────

def test_af10_call_planner():
    llm = _mock_llm(["def workflow(df, rm):\n    return df"])
    result = _call_planner(llm, "test prompt")
    assert "def workflow" in result


# ── T-AF-11: _TracingTool records invocations ────────────────────────────────

def test_af11_tracing_tool():
    trace = []
    tool = _TracingTool(name="test", tool=_MockResource(), trace=trace)
    df = pd.DataFrame({"text": ["hello"]})
    out = tool.predict_batch(df)
    assert len(trace) == 1
    assert trace[0]["tool"] == "test"
    assert trace[0]["method"] == "predict_batch"
    assert "label" in out.columns


# ── T-AF-12: _TracingResourceManager wraps get() ─────────────────────────────

def test_af12_tracing_rm():
    rm = _MockResourceManager()
    trace = []
    trm = _TracingResourceManager(rm, trace)
    tool = trm.get("MockTool")
    assert isinstance(tool, _TracingTool)


# ── T-AF-13: _WorkflowRunner runs simple workflow ────────────────────────────

def test_af13_workflow_runner():
    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a", "b"]})
    runner = _WorkflowRunner(
        resource_manager=rm,
        df_validation=df,
        df_full=df,
        quality_fn=None,
        input_cols=["text"],
        required_output_cols=["text"],
    )
    code = 'def workflow(df, rm):\n    return df[["text"]]'
    res = runner.run(code, mode="validation")
    assert res.success
    assert res.n_rows_out == 2


def test_af13b_workflow_runner_bad_code():
    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a"]})
    runner = _WorkflowRunner(
        resource_manager=rm,
        df_validation=df,
        df_full=df,
        quality_fn=None,
        input_cols=["text"],
        required_output_cols=["output"],
    )
    code = 'def workflow(df, rm):\n    return df'  # missing "output" col
    res = runner.run(code, mode="validation")
    assert not res.success


# ── T-AF-14: _compute_quality ────────────────────────────────────────────────

def test_af14_compute_quality_callable():
    def evaluator(pred, gt):
        return {"quality": 0.9}
    pred = pd.DataFrame({"x": [1]})
    gt = pd.DataFrame({"x": [1]})
    q, err, raw = _compute_quality(evaluator, pred, None, gt)
    assert q == 0.9
    assert err is None


def test_af14b_compute_quality_none_evaluator():
    pred = pd.DataFrame({"x": [1]})
    gt = pd.DataFrame({"x": [1]})
    q, err, raw = _compute_quality(None, pred, None, gt)
    assert q is None
    assert "None" in err


# ── T-AF-15: _AflowDumper disabled ───────────────────────────────────────────

def test_af15_dumper_disabled():
    dumper = _AflowDumper(None)
    assert not dumper.enabled
    dumper.start()  # no-op
    dumper.save_prompt("init", "test")  # no-op
    assert dumper.save_code(0, "code") == ""


# ── T-AF-16: run_aflow_pipeline smoke test ────────────────────────────────────

def test_af16_run_aflow_pipeline_smoke():
    """Smoke test: run the full pipeline with a mock LLM and trivial workflow."""
    simple_code = 'def workflow(df, rm):\n    return df[["text"]]'
    llm = _mock_llm([simple_code] * 100)

    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["hello", "world"]})

    class _Config:
        class logical:
            planning_model = llm
        class physical:
            planning_lm = None
            w_quality = 1.0
            w_cost = 0.4
            w_latency = 0.3
        class common:
            aflow_max_rounds = 1
            aflow_validation_rounds = 1
            aflow_sample_k = 2
            aflow_seed = 42
            aflow_temperature = 0.0
            aflow_alpha = 0.2
            aflow_lambda = 0.3
            aflow_check_convergence = False
            aflow_convergence_top_k = 3
            aflow_convergence_consecutive = 5
            aflow_dump_dir = None

    result = run_aflow_pipeline(
        user_instruction="return text",
        input_cols=["text"],
        output_cols=["text"],
        df=df,
        config=_Config(),
        resource_manager=rm,
    )

    assert isinstance(result, pd.DataFrame)
    assert "text" in result.columns
    assert len(result) == 2


# ── T-AF-17: _ExperienceStore ────────────────────────────────────────────────

def test_af17_experience_record_and_format():
    """Experience store records modifications and formats prohibitions."""
    exp = _ExperienceStore()

    # No data yet
    text = exp.format_experience(1)
    assert "No experience data" in text
    assert exp.check_modification(1, "add review step") is True

    # Record a failure
    exp.record(child_round=2, parent_round=1, modification="add review step",
               before_score=0.5, after_score=0.3)
    text = exp.format_experience(1)
    assert "Absolutely prohibit" in text
    assert "add review step" in text
    assert "0.3" in text

    # Same modification should be rejected
    assert exp.check_modification(1, "add review step") is False

    # Different modification should be accepted
    assert exp.check_modification(1, "switch to cheaper tool") is True

    # Record a success
    exp.record(child_round=3, parent_round=1, modification="use ensemble",
               before_score=0.5, after_score=0.7)
    text = exp.format_experience(1)
    assert "use ensemble" in text

    # Success modification also prohibited (forces novelty)
    assert exp.check_modification(1, "use ensemble") is False


def test_af17b_experience_different_parents():
    """Experience is tracked per parent round independently."""
    exp = _ExperienceStore()
    exp.record(child_round=2, parent_round=1, modification="mod A",
               before_score=0.5, after_score=0.3)
    # mod A blocked on parent 1, allowed on parent 3
    assert exp.check_modification(1, "mod A") is False
    assert exp.check_modification(3, "mod A") is True


# ── T-AF-18: _ConvergenceChecker ─────────────────────────────────────────────

def test_af18_convergence_not_enough_rounds():
    """Need at least top_k+1 rounds to check convergence."""
    checker = _ConvergenceChecker(top_k=3, z=0, consecutive_rounds=2)
    # Only 3 rounds (need 4)
    scores = {1: [0.5], 2: [0.6], 3: [0.7]}
    converged, _, _ = checker.check(scores)
    assert not converged


def test_af18b_convergence_detected():
    """Convergence detected when scores stabilise with z=0."""
    checker = _ConvergenceChecker(top_k=2, z=0, consecutive_rounds=3)
    # Scores stabilise after round 4
    scores = {
        1: [0.5],
        2: [0.7],
        3: [0.8],
        4: [0.80],
        5: [0.80],
        6: [0.80],
        7: [0.80],
    }
    converged, conv_round, final_round = checker.check(scores)
    assert converged
    assert final_round is not None


def test_af18c_no_convergence():
    """No convergence when scores keep changing."""
    checker = _ConvergenceChecker(top_k=2, z=0, consecutive_rounds=3)
    scores = {1: [0.1], 2: [0.3], 3: [0.5], 4: [0.7], 5: [0.9]}
    converged, _, _ = checker.check(scores)
    assert not converged


# ── T-AF-19: Soft mixed probability selection ────────────────────────────────

def test_af19_select_round_returns_valid():
    """_select_round returns one of the input items."""
    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )
    llm = _mock_llm(["def workflow(df, rm):\n    return df"])
    opt = _AFlowOptimizer(
        runner=runner, planner_model=llm, instruction="test",
        input_cols=["text"], output_cols=["text"],
        max_rounds=1, validation_rounds=1, sample_k=3, temperature=0.0,
        wq=1.0, wc=0.4, wt=0.3, seed=42, cost_scale_hint=1.0,
        dump_dir=None, alpha=0.2, lambda_=0.3,
        check_convergence=False, convergence_top_k=3, convergence_consecutive=5,
    )

    items = [
        {"round": 1, "score": 0.5},
        {"round": 2, "score": 0.8},
        {"round": 3, "score": 0.3},
    ]
    selected = opt._select_round(items)
    assert selected["round"] in [1, 2, 3]


# ── T-AF-20: Multi-run evaluation ────────────────────────────────────────────

def test_af20_evaluate_round_multiple_runs():
    """_evaluate_round runs validation_rounds times and averages."""
    rm = _MockResourceManager()
    df = pd.DataFrame({"text": ["a", "b"]})
    runner = _WorkflowRunner(
        resource_manager=rm, df_validation=df, df_full=df,
        quality_fn=None, input_cols=["text"], required_output_cols=["text"],
    )
    llm = _mock_llm(["x"])
    opt = _AFlowOptimizer(
        runner=runner, planner_model=llm, instruction="test",
        input_cols=["text"], output_cols=["text"],
        max_rounds=1, validation_rounds=3, sample_k=2, temperature=0.0,
        wq=1.0, wc=0.4, wt=0.3, seed=42, cost_scale_hint=1.0,
        dump_dir=None, alpha=0.2, lambda_=0.3,
        check_convergence=False, convergence_top_k=3, convergence_consecutive=5,
    )

    code = 'def workflow(df, rm):\n    return df[["text"]]'
    avg = opt._evaluate_round(code, round_num=1)
    assert 1 in opt.round_scores
    assert len(opt.round_scores[1]) == 3  # 3 validation runs
    assert isinstance(avg, float)
