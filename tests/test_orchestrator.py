"""
T-ORCH-01~13 — CadenzaOrchestrator tests.

All planners and execution engine are mocked. Tests verify orchestrator logic:
  - track_id injection / removal
  - sem_filter row selection via track_id
  - sem_map column merging
  - sem_join cartesian + filter + suffix
  - is_optimization_available thresholds
  - prompt builders
  - _apply_suffixes helper
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from cadenza.adapters.types import GenerateResult, Usage
from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.config import CadenzaConfig, CommonConfig
from cadenza.common.constants import TRACK_ID_COL
from cadenza.common.logical import Plan, ScanNode
from cadenza.common.physical import PhysicalPlan
from cadenza.execution.result import ExecutionResult, NodeStat
from cadenza.orchestrator import (
    CadenzaOrchestrator,
    _apply_suffixes,
    _df_to_docs,
)
from cadenza.planner.physical.config import PhysicalConfig


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _minimal_plan(table: str = "input") -> Plan:
    return Plan(nodes=[ScanNode(id="n0", table=table)], output="n0")


def _physical_plan(table: str = "input") -> PhysicalPlan:
    return PhysicalPlan(plan=_minimal_plan(table), router_fns={})


def _exec_result(df: pd.DataFrame) -> ExecutionResult:
    return ExecutionResult(output=df, stats=[])


def _make_orchestrator(
    result_df: pd.DataFrame,
    physical_plan: Optional[PhysicalPlan] = None,
) -> CadenzaOrchestrator:
    """Build an orchestrator with mocked planners and engine.

    Uses the config-based constructor, then replaces internal components with
    mocks so tests exercise only orchestrator logic (tracking, merging, etc.).
    """
    catalog = CadenzaCatalog()
    pp = physical_plan or _physical_plan()

    orch = CadenzaOrchestrator(catalog=catalog, rm=MagicMock())

    # Replace auto-built components with mocks
    orch.logical_planner = MagicMock()
    orch.logical_planner.plan_candidates.return_value = [_minimal_plan()]

    orch.physical_planner = MagicMock()
    orch.physical_planner.plan.return_value = pp

    orch.execution_engine = MagicMock()
    orch.execution_engine.execute.return_value = _exec_result(result_df)

    return orch


# ── T-ORCH-01: sem_filter correct rows ────────────────────────────────────────

def test_orch_01_sem_filter_returns_rows_by_track_id():
    df = pd.DataFrame({"id": [1, 2, 3], "text": ["a", "b", "c"]})
    # pipeline returns only rows with track_id 0 and 2
    result_from_engine = pd.DataFrame({
        TRACK_ID_COL: [0, 2],
        "id": [1, 3],
        "text": ["a", "c"],
    })
    orch = _make_orchestrator(result_from_engine)

    filtered, _ = orch.sem_filter("keep rows", df)

    assert list(filtered["id"]) == [1, 3]


# ── T-ORCH-02: sem_filter empty pipeline result ───────────────────────────────

def test_orch_02_sem_filter_empty_result_returns_empty_df():
    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    empty = pd.DataFrame({TRACK_ID_COL: [], "id": [], "text": []})
    orch = _make_orchestrator(empty)

    filtered, _ = orch.sem_filter("keep rows", df)

    assert len(filtered) == 0
    assert "id" in filtered.columns


# ── T-ORCH-03: sem_filter track_id injection / removal ────────────────────────

def test_orch_03_track_id_auto_injected_and_removed():
    df = pd.DataFrame({"text": ["hello", "world"]})
    assert TRACK_ID_COL not in df.columns

    result_from_engine = pd.DataFrame({TRACK_ID_COL: [0], "text": ["hello"]})
    orch = _make_orchestrator(result_from_engine)

    filtered, _ = orch.sem_filter("filter", df)

    # track_id must be absent in final output (was not in original df)
    assert TRACK_ID_COL not in filtered.columns


def test_orch_03_track_id_preserved_if_already_present():
    df = pd.DataFrame({"text": ["a", "b"], TRACK_ID_COL: [10, 20]})
    result_from_engine = pd.DataFrame({TRACK_ID_COL: [10], "text": ["a"]})
    orch = _make_orchestrator(result_from_engine)

    filtered, _ = orch.sem_filter("filter", df)

    assert TRACK_ID_COL in filtered.columns


# ── T-ORCH-04: sem_map column added ───────────────────────────────────────────

def test_orch_04_sem_map_adds_suffix_column():
    df = pd.DataFrame({"text": ["a", "b"]})

    # Pipeline returns track_id + map_output column
    result_from_engine = pd.DataFrame({
        TRACK_ID_COL: [0, 1],
        "text": ["a", "b"],
        "map_output": ["cat", "dog"],
    })
    orch = _make_orchestrator(result_from_engine)

    mapped, _ = orch.sem_map("classify", df, suffix="_label")

    assert "_label" in mapped.columns
    assert list(mapped["_label"]) == ["cat", "dog"]


def test_orch_04_sem_map_preserves_original_columns():
    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    result_from_engine = pd.DataFrame({
        TRACK_ID_COL: [0, 1],
        "id": [1, 2],
        "text": ["a", "b"],
        "map_output": ["x", "y"],
    })
    orch = _make_orchestrator(result_from_engine)

    mapped, _ = orch.sem_map("classify", df)

    assert "id" in mapped.columns
    assert "text" in mapped.columns


# ── T-ORCH-05: sem_map empty pipeline result ─────────────────────────────────

def test_orch_05_sem_map_empty_result_fills_none():
    df = pd.DataFrame({"text": ["a", "b"]})
    empty = pd.DataFrame()
    orch = _make_orchestrator(empty)

    mapped, _ = orch.sem_map("classify", df, suffix="_out")

    assert "_out" in mapped.columns
    assert mapped["_out"].isna().all()


# ── T-ORCH-06: sem_join cartesian + filter + suffix ──────────────────────────

def test_orch_06_sem_join_produces_left_right_suffixes():
    l1 = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    l2 = pd.DataFrame({"id": [10, 20], "info": ["x", "y"]})

    # sem_filter (called internally) returns 2 matched rows from cartesian.
    # The fixed sem_join recovers original cartesian indices via TRACK_ID_COL,
    # so the mocked return must include TRACK_ID_COL with original indices.
    matched = pd.DataFrame({"val": ["a", "b"], "info": ["x", "y"], TRACK_ID_COL: [0, 3]})

    orch = _make_orchestrator(pd.DataFrame())  # engine result won't be used directly
    with patch.object(orch, "sem_filter", return_value=(matched, {})):
        joined, _ = orch.sem_join(
            l1, l2, "match",
            left_on_map={"val": "val"},
            right_on_map={"info": "info"},
        )

    # Because l1 and l2 both have "id", they should get :left / :right suffixes
    assert "id:left" in joined.columns or "id:right" in joined.columns


# ── T-ORCH-07: sem_join empty filter result ──────────────────────────────────

def test_orch_07_sem_join_empty_filter_returns_correct_schema():
    l1 = pd.DataFrame({"id": [1], "val": ["a"]})
    l2 = pd.DataFrame({"id": [10], "info": ["x"]})

    orch = _make_orchestrator(pd.DataFrame())
    with patch.object(orch, "sem_filter", return_value=(pd.DataFrame(), {})):
        joined, _ = orch.sem_join(
            l1, l2, "match",
            left_on_map={"val": "val"},
            right_on_map={"info": "info"},
        )

    assert len(joined) == 0


# ── T-ORCH-08: is_optimization_available config=None ─────────────────────────

def test_orch_08_none_config_returns_false():
    df = pd.DataFrame({"x": range(100)})
    assert CadenzaOrchestrator.is_optimization_available(df, None) is False


# ── T-ORCH-09: is_optimization_available threshold=0 ─────────────────────────

def test_orch_09_zero_threshold_returns_true():
    df = pd.DataFrame({"x": range(5)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 0
    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is True


def test_orch_09_no_direct_exec_model_returns_true():
    df = pd.DataFrame({"x": range(5)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 100
    cfg.common.direct_exec_model = None
    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is True


# ── T-ORCH-10: is_optimization_available input_size <= threshold ─────────────

def test_orch_10_small_input_returns_false():
    df = pd.DataFrame({"x": range(5)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10
    cfg.common.direct_exec_model = MagicMock()  # non-None

    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is False


def test_orch_10_large_input_returns_true():
    df = pd.DataFrame({"x": range(50)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10
    cfg.common.direct_exec_model = MagicMock()

    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is True


def test_orch_10_join_uses_cartesian_size():
    df1 = pd.DataFrame({"x": range(4)})
    df2 = pd.DataFrame({"y": range(4)})  # 4*4=16 > threshold 10
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10
    cfg.common.direct_exec_model = MagicMock()

    assert CadenzaOrchestrator.is_optimization_available(df1, cfg, df_2=df2) is True


# ── T-ORCH-11: _construct_fewshot_filter_prompt header ────────────────────────

def test_orch_11_filter_prompt_header_always_present():
    orch = _make_orchestrator(pd.DataFrame())
    prompt = orch._construct_fewshot_filter_prompt("keep batteries", [], [])
    assert "keep batteries" in prompt
    assert "Filtering" in prompt


def test_orch_11_filter_prompt_includes_pos_neg_examples():
    orch = _make_orchestrator(pd.DataFrame())
    pos = [{"text": "battery drain"}]
    neg = [{"text": "great camera"}]
    prompt = orch._construct_fewshot_filter_prompt("battery complaints", pos, neg)
    assert "PASS" in prompt
    assert "DROP" in prompt


# ── T-ORCH-12: _construct_fewshot_map_prompt ──────────────────────────────────

def test_orch_12_map_prompt_header_always_present():
    orch = _make_orchestrator(pd.DataFrame())
    prompt = orch._construct_fewshot_map_prompt("classify review", [], [])
    assert "classify review" in prompt
    assert "Map" in prompt or "Generation" in prompt


def test_orch_12_map_prompt_includes_examples():
    orch = _make_orchestrator(pd.DataFrame())
    docs = [{"text": "crashes"}]
    answers = ["Bug Report"]
    prompt = orch._construct_fewshot_map_prompt("classify", docs, answers)
    assert "Bug Report" in prompt
    assert "crashes" in prompt


# ── T-ORCH-13: _apply_suffixes ────────────────────────────────────────────────

def test_orch_13_apply_suffixes_renames_overlapping_cols():
    df_a = pd.DataFrame({"id": [1, 2], "val": ["a", "b"]})
    df_b = pd.DataFrame({"id": [10], "info": ["x"]})
    result = _apply_suffixes(df_a, df_b, "left")
    assert "id:left" in result.columns
    assert "val" in result.columns  # non-overlapping columns unchanged


def test_orch_13_apply_suffixes_no_overlap_unchanged():
    df_a = pd.DataFrame({"x": [1]})
    df_b = pd.DataFrame({"y": [2]})
    result = _apply_suffixes(df_a, df_b, "left")
    assert "x" in result.columns
    assert "x:left" not in result.columns


# ── T-ORCH-14: direct filter — below threshold uses LLM directly ──────────────

def _mock_direct_model(outputs: list[str]) -> MagicMock:
    m = MagicMock()
    m.generate.return_value = GenerateResult(
        outputs=outputs, usage=Usage(), model="mock-direct"
    )
    return m


def test_orch_14_direct_filter_keeps_true_rows():
    df = pd.DataFrame({"text": ["good", "bad", "ok"]})
    model = _mock_direct_model(["true", "false", "True"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    orch = _make_orchestrator(pd.DataFrame())

    filtered, stats = orch.sem_filter("keep good rows", df, cadenza_config=cfg)

    assert list(filtered["text"]) == ["good", "ok"]
    assert stats.get("direct_exec") is True
    orch.logical_planner.plan_candidates.assert_not_called()


def test_orch_14_direct_filter_removes_track_id_if_not_in_original():
    df = pd.DataFrame({"text": ["a", "b"]})
    model = _mock_direct_model(["true", "false"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    orch = _make_orchestrator(pd.DataFrame())
    filtered, _ = orch.sem_filter("keep", df, cadenza_config=cfg)

    assert TRACK_ID_COL not in filtered.columns


def test_orch_14_direct_filter_not_triggered_above_threshold():
    df = pd.DataFrame({"text": [f"row{i}" for i in range(20)]})
    model = _mock_direct_model(["true"] * 20)
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    # Engine returns subset to simulate pipeline
    result_df = pd.DataFrame({TRACK_ID_COL: list(range(20)), "text": [f"row{i}" for i in range(20)]})
    orch = _make_orchestrator(result_df)

    orch.sem_filter("keep", df, cadenza_config=cfg)

    # 20 rows > threshold 10 → pipeline should be used
    orch.logical_planner.plan_candidates.assert_called_once()
    model.generate.assert_not_called()


def test_orch_14_direct_filter_no_model_uses_pipeline():
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=None))

    result_df = pd.DataFrame({TRACK_ID_COL: [0, 1, 2], "text": ["a", "b", "c"]})
    orch = _make_orchestrator(result_df)

    orch.sem_filter("keep", df, cadenza_config=cfg)

    orch.logical_planner.plan_candidates.assert_called_once()


# ── T-ORCH-15: direct map — below threshold uses LLM directly ────────────────

def test_orch_15_direct_map_adds_suffix_column():
    df = pd.DataFrame({"text": ["hello", "world"]})
    model = _mock_direct_model(["greeting", "noun"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    orch = _make_orchestrator(pd.DataFrame())

    mapped, stats = orch.sem_map("classify", df, suffix="_label", cadenza_config=cfg)

    assert "_label" in mapped.columns
    assert list(mapped["_label"]) == ["greeting", "noun"]
    assert stats.get("direct_exec") is True
    orch.logical_planner.plan_candidates.assert_not_called()


def test_orch_15_direct_map_preserves_original_columns():
    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    model = _mock_direct_model(["x", "y"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    orch = _make_orchestrator(pd.DataFrame())
    mapped, _ = orch.sem_map("classify", df, suffix="_out", cadenza_config=cfg)

    assert "id" in mapped.columns
    assert "text" in mapped.columns
    assert TRACK_ID_COL not in mapped.columns


def test_orch_15_direct_map_not_triggered_above_threshold():
    df = pd.DataFrame({"text": [f"row{i}" for i in range(20)]})
    model = _mock_direct_model(["x"] * 20)
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10, direct_exec_model=model))

    result_df = pd.DataFrame({
        TRACK_ID_COL: list(range(20)),
        "text": [f"row{i}" for i in range(20)],
        "map_output": ["v"] * 20,
    })
    orch = _make_orchestrator(result_df)

    orch.sem_map("classify", df, cadenza_config=cfg)

    orch.logical_planner.plan_candidates.assert_called_once()
    model.generate.assert_not_called()


# ── T-ORCH-16: sem_extract ────────────────────────────────────────────────


def test_orch_16_extract_adds_output_columns():
    df = pd.DataFrame({"text": ["The product is great", "Terrible service"]})
    model = _mock_direct_model([
        '{"sentiment": "positive", "rating": "5"}',
        '{"sentiment": "negative", "rating": "1"}',
    ])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, stats = orch.sem_extract(
        df, input_cols=["text"],
        output_cols={"sentiment": "positive/negative", "rating": "1-5"},
        cadenza_config=cfg,
    )

    assert "sentiment" in result.columns
    assert "rating" in result.columns
    assert list(result["sentiment"]) == ["positive", "negative"]
    assert list(result["rating"]) == ["5", "1"]
    assert stats.get("direct_exec") is True


def test_orch_16_extract_preserves_original_columns():
    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    model = _mock_direct_model(['{"mood": "happy"}', '{"mood": "sad"}'])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_extract(
        df, input_cols=["text"],
        output_cols={"mood": None},
        cadenza_config=cfg,
    )

    assert "id" in result.columns
    assert "text" in result.columns
    assert list(result["id"]) == [1, 2]


def test_orch_16_extract_handles_malformed_json():
    df = pd.DataFrame({"text": ["hello", "world"]})
    model = _mock_direct_model(["not json at all", "also bad"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_extract(
        df, input_cols=["text"],
        output_cols={"field": "something"},
        cadenza_config=cfg,
    )

    # Should still have the column, but values should be None
    assert "field" in result.columns
    assert result["field"].isna().all()


def test_orch_16_extract_handles_json_embedded_in_text():
    df = pd.DataFrame({"text": ["test"]})
    model = _mock_direct_model(['Here is the result: {"topic": "AI"}'])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_extract(
        df, input_cols=["text"],
        output_cols={"topic": None},
        cadenza_config=cfg,
    )

    assert result.at[0, "topic"] == "AI"


def test_orch_16_extract_no_model_raises():
    df = pd.DataFrame({"text": ["hello"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=None))

    orch = _make_orchestrator(pd.DataFrame())
    with pytest.raises(ValueError, match="sem_extract requires"):
        orch.sem_extract(df, ["text"], {"f": None}, cadenza_config=cfg)


# ── T-ORCH-17: sem_agg ──────────────────────────────────────────────────


def test_orch_17_agg_produces_single_row():
    df = pd.DataFrame({"text": ["doc1", "doc2", "doc3"]})
    model = _mock_direct_model(["Summary of all documents"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, stats = orch.sem_agg(
        "Summarize the key points",
        df, cols=["text"],
        cadenza_config=cfg,
    )

    assert len(result) == 1
    assert "_output" in result.columns
    assert result.at[0, "_output"] == "Summary of all documents"
    assert stats.get("direct_exec") is True


def test_orch_17_agg_custom_suffix():
    df = pd.DataFrame({"text": ["a", "b"]})
    model = _mock_direct_model(["combined"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_agg(
        "Summarize", df, cols=["text"],
        suffix="_summary",
        cadenza_config=cfg,
    )

    assert "_summary" in result.columns


def test_orch_17_agg_with_group_by():
    df = pd.DataFrame({
        "category": ["A", "A", "B", "B"],
        "text": ["a1", "a2", "b1", "b2"],
    })
    # Each group has 2 docs → each _direct_agg call gets 1 batch → 1 output
    model = MagicMock()
    model.generate = MagicMock(side_effect=lambda prompts, **kw: GenerateResult(
        outputs=[f"summary_{i}" for i in range(len(prompts))],
        usage=Usage(), model="mock",
    ))
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, stats = orch.sem_agg(
        "Summarize", df,
        cols=["text"],
        group_by=["category"],
        cadenza_config=cfg,
    )

    assert len(result) == 2
    assert "category" in result.columns
    assert "_output" in result.columns
    assert set(result["category"].tolist()) == {"A", "B"}


def test_orch_17_agg_hierarchical_batching():
    """When docs exceed batch_size, multiple levels of aggregation happen."""
    df = pd.DataFrame({"text": [f"doc{i}" for i in range(25)]})
    # First call: 3 batches of ~10 → 3 summaries
    # Second call: 1 batch of 3 → 1 final summary
    model = MagicMock()
    call_count = [0]
    def fake_generate(prompts, **kw):
        call_count[0] += 1
        n = len(prompts)
        if n > 1:
            return GenerateResult(
                outputs=[f"partial_{i}" for i in range(n)],
                usage=Usage(), model="mock",
            )
        return GenerateResult(outputs=["final summary"], usage=Usage(), model="mock")
    model.generate = fake_generate
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_agg("Summarize", df, cols=["text"], cadenza_config=cfg)

    assert len(result) == 1
    assert result.at[0, "_output"] == "final summary"
    assert call_count[0] >= 2  # at least 2 levels of aggregation


def test_orch_17_agg_no_model_raises():
    df = pd.DataFrame({"text": ["a"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=None))

    orch = _make_orchestrator(pd.DataFrame())
    with pytest.raises(ValueError, match="sem_agg requires"):
        orch.sem_agg("Summarize", df, cadenza_config=cfg)


# ── T-ORCH-18: sem_topk ─────────────────────────────────────────────────


def test_orch_18_topk_returns_k_rows():
    df = pd.DataFrame({"title": ["AI guide", "ML tutorial", "DS intro", "DL primer"]})
    # For quicksort: comparisons will be batched. "Document 1" means first is better.
    model = MagicMock()
    model.generate = MagicMock(side_effect=lambda prompts, **kw: GenerateResult(
        outputs=["Document 1"] * len(prompts),
        usage=Usage(), model="mock",
    ))
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, stats = orch.sem_topk(
        "Most relevant to beginners",
        df, k=2, cols=["title"],
        cadenza_config=cfg,
    )

    assert len(result) == 2
    assert "title" in result.columns
    assert stats["k"] == 2
    assert stats["n"] == 4


def test_orch_18_topk_k_greater_than_n():
    df = pd.DataFrame({"text": ["a", "b"]})
    model = _mock_direct_model(["Document 1"])  # one comparison for 2 items
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, stats = orch.sem_topk(
        "best", df, k=10, cols=["text"],
        cadenza_config=cfg,
    )

    assert len(result) == 2  # can't return more than N
    assert stats["k"] == 2


def test_orch_18_topk_preserves_columns():
    df = pd.DataFrame({"id": [1, 2, 3], "text": ["a", "b", "c"]})
    model = MagicMock()
    model.generate = MagicMock(side_effect=lambda prompts, **kw: GenerateResult(
        outputs=["Document 1"] * len(prompts),
        usage=Usage(), model="mock",
    ))
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_topk("best", df, k=2, cadenza_config=cfg)

    assert "id" in result.columns
    assert "text" in result.columns


def test_orch_18_topk_naive_for_small_n():
    """N<=3 uses naive all-pairs voting."""
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    # 3 pairs: (a,b), (a,c), (b,c) → "Document 2" always wins → c wins
    model = _mock_direct_model(["Document 2", "Document 2", "Document 2"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=model, direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame())
    result, _ = orch.sem_topk("best", df, k=1, cols=["text"], cadenza_config=cfg)

    assert len(result) == 1
    # "c" should win (most votes from "Document 2" choices)
    assert result.at[0, "text"] == "c"


def test_orch_18_topk_no_model_raises():
    df = pd.DataFrame({"text": ["a"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_model=None))

    orch = _make_orchestrator(pd.DataFrame())
    with pytest.raises(ValueError, match="sem_topk requires"):
        orch.sem_topk("best", df, k=1, cadenza_config=cfg)
