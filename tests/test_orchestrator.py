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
    default_lm: Any = None,
) -> CadenzaOrchestrator:
    """Build an orchestrator with mocked planners and engine.

    Uses the config-based constructor, then replaces internal components with
    mocks so tests exercise only orchestrator logic (tracking, merging, etc.).

    If ``default_lm`` is given, it is exposed via ``_get_default_lm()`` so
    direct-exec paths can find it (replaces the old ``direct_exec_model``
    config slot).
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

    # Inject default LLM (replaces old direct_exec_model config slot)
    if default_lm is not None:
        orch._get_default_lm = lambda: default_lm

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


# ── T-ORCH-10: is_optimization_available input_size <= threshold ─────────────

def test_orch_10_small_input_returns_false():
    df = pd.DataFrame({"x": range(5)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10

    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is False


def test_orch_10_large_input_returns_true():
    df = pd.DataFrame({"x": range(50)})
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10

    assert CadenzaOrchestrator.is_optimization_available(df, cfg) is True


def test_orch_10_join_uses_cartesian_size():
    df1 = pd.DataFrame({"x": range(4)})
    df2 = pd.DataFrame({"y": range(4)})  # 4*4=16 > threshold 10
    cfg = CadenzaConfig.default()
    cfg.common.direct_exec_threshold = 10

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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)

    filtered, stats = orch.sem_filter("keep good rows", df, cadenza_config=cfg)

    assert list(filtered["text"]) == ["good", "ok"]
    assert stats.get("direct_exec") is True
    orch.logical_planner.plan_candidates.assert_not_called()


def test_orch_14_direct_filter_removes_track_id_if_not_in_original():
    df = pd.DataFrame({"text": ["a", "b"]})
    model = _mock_direct_model(["true", "false"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    filtered, _ = orch.sem_filter("keep", df, cadenza_config=cfg)

    assert TRACK_ID_COL not in filtered.columns


def test_orch_14_direct_filter_not_triggered_above_threshold():
    df = pd.DataFrame({"text": [f"row{i}" for i in range(20)]})
    model = _mock_direct_model(["true"] * 20)
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    # Engine returns subset to simulate pipeline
    result_df = pd.DataFrame({TRACK_ID_COL: list(range(20)), "text": [f"row{i}" for i in range(20)]})
    orch = _make_orchestrator(result_df, default_lm=model)

    orch.sem_filter("keep", df, cadenza_config=cfg)

    # 20 rows > threshold 10 → pipeline should be used
    orch.logical_planner.plan_candidates.assert_called_once()
    model.generate.assert_not_called()


def test_orch_14_direct_filter_no_model_uses_pipeline():
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    result_df = pd.DataFrame({TRACK_ID_COL: [0, 1, 2], "text": ["a", "b", "c"]})
    orch = _make_orchestrator(result_df)

    orch.sem_filter("keep", df, cadenza_config=cfg)

    orch.logical_planner.plan_candidates.assert_called_once()


# ── T-ORCH-15: direct map — below threshold uses LLM directly ────────────────

def test_orch_15_direct_map_adds_suffix_column():
    df = pd.DataFrame({"text": ["hello", "world"]})
    model = _mock_direct_model(["greeting", "noun"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)

    mapped, stats = orch.sem_map("classify", df, suffix="_label", cadenza_config=cfg)

    assert "_label" in mapped.columns
    assert list(mapped["_label"]) == ["greeting", "noun"]
    assert stats.get("direct_exec") is True
    orch.logical_planner.plan_candidates.assert_not_called()


def test_orch_15_direct_map_preserves_original_columns():
    df = pd.DataFrame({"id": [1, 2], "text": ["a", "b"]})
    model = _mock_direct_model(["x", "y"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    mapped, _ = orch.sem_map("classify", df, suffix="_out", cadenza_config=cfg)

    assert "id" in mapped.columns
    assert "text" in mapped.columns
    assert TRACK_ID_COL not in mapped.columns


def test_orch_15_direct_map_not_triggered_above_threshold():
    df = pd.DataFrame({"text": [f"row{i}" for i in range(20)]})
    model = _mock_direct_model(["x"] * 20)
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=10))

    result_df = pd.DataFrame({
        TRACK_ID_COL: list(range(20)),
        "text": [f"row{i}" for i in range(20)],
        "map_output": ["v"] * 20,
    })
    orch = _make_orchestrator(result_df, default_lm=model)

    orch.sem_map("classify", df, cadenza_config=cfg)

    orch.logical_planner.plan_candidates.assert_called_once()
    model.generate.assert_not_called()


# ── T-ORCH-15a: _stratified_from_ranking ────────────────────────────────────

def test_stratified_from_ranking_draws_from_three_strata():
    from cadenza.orchestrator import _stratified_from_ranking
    import random
    ranking = list(range(30))  # 0..29, best first
    picked = _stratified_from_ranking(ranking, n=8, rng=random.Random(0))
    assert len(picked) == 8
    assert len(set(picked)) == 8  # no duplicates
    # At least one pick from the top third (0..9) and one from bottom (20..29).
    assert any(x < 10 for x in picked), "expected at least one top-stratum pick"
    assert any(x >= 20 for x in picked), "expected at least one bottom-stratum pick"


def test_stratified_from_ranking_returns_all_when_n_exceeds_len():
    from cadenza.orchestrator import _stratified_from_ranking
    import random
    picked = _stratified_from_ranking([1, 2, 3], n=10, rng=random.Random(0))
    assert sorted(picked) == [1, 2, 3]


def test_stratified_from_ranking_empty_inputs():
    from cadenza.orchestrator import _stratified_from_ranking
    import random
    assert _stratified_from_ranking([], n=5, rng=random.Random(0)) == []
    assert _stratified_from_ranking([1, 2, 3], n=0, rng=random.Random(0)) == []


# ── T-ORCH-15c: _rank_rows_by_instruction_similarity ─────────────────────────

def test_rank_rows_returns_none_when_no_rm():
    orch = _make_orchestrator(pd.DataFrame())
    orch.rm = None
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    assert orch._rank_rows_by_instruction_similarity(df, "hi", ["text"]) is None


def test_rank_rows_returns_none_on_wrong_resource_type():
    orch = _make_orchestrator(pd.DataFrame())
    rm = MagicMock()
    rm.get = MagicMock(return_value=MagicMock())  # not an EmbeddingAdapterResource
    orch.rm = rm
    df = pd.DataFrame({"text": ["a", "b"]})
    assert orch._rank_rows_by_instruction_similarity(df, "hi", ["text"]) is None


def test_rank_rows_orders_by_cosine_similarity():
    # Rows 0 and 2 look like 'a fluffy cat'; row 1 like 'jet engine'.
    df = pd.DataFrame({"text": [
        "a small cat with fur",
        "turbine jet engine combustion",
        "cat purring softly",
    ]})
    instruction = "cat"

    def _fake_predict(inputs):
        # Real resource returns a DataFrame with an ``embedding`` column.
        vecs = [[1, 0], [1, 0.1], [0, 1], [0.9, 0.1]]
        return pd.DataFrame({"embedding": vecs})

    from cadenza.resource.bridges import EmbeddingAdapterResource
    real = EmbeddingAdapterResource.__new__(EmbeddingAdapterResource)
    real.predict_batch = _fake_predict

    rm = MagicMock()
    rm.get = MagicMock(return_value=real)
    orch = _make_orchestrator(pd.DataFrame())
    orch.rm = rm

    ranking = orch._rank_rows_by_instruction_similarity(df, instruction, ["text"])
    assert ranking is not None
    # Jet-engine row should rank last (lowest similarity to 'cat').
    assert ranking[-1] == 1


def test_rank_rows_returns_none_on_embed_exception():
    from cadenza.resource.bridges import EmbeddingAdapterResource
    real = EmbeddingAdapterResource.__new__(EmbeddingAdapterResource)

    def _raise(inputs):
        raise RuntimeError("embed exploded")
    real.predict_batch = _raise
    rm = MagicMock()
    rm.get = MagicMock(return_value=real)
    orch = _make_orchestrator(pd.DataFrame())
    orch.rm = rm
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    assert orch._rank_rows_by_instruction_similarity(df, "q", ["text"]) is None


def test_rank_rows_returns_none_on_length_mismatch():
    from cadenza.resource.bridges import EmbeddingAdapterResource
    real = EmbeddingAdapterResource.__new__(EmbeddingAdapterResource)
    real.predict_batch = lambda inputs: pd.DataFrame(
        {"embedding": [[1.0]] * (len(inputs) - 1)}
    )
    rm = MagicMock()
    rm.get = MagicMock(return_value=real)
    orch = _make_orchestrator(pd.DataFrame())
    orch.rm = rm
    df = pd.DataFrame({"text": ["a", "b"]})
    assert orch._rank_rows_by_instruction_similarity(df, "q", ["text"]) is None


# ── T-ORCH-15b: _build_direct_content inline image placement ─────────────────

def _make_pil(color: str = "red"):
    from PIL import Image
    return Image.new("RGB", (4, 4), color=color)


def test_build_direct_content_pure_text_no_placeholders():
    from cadenza.orchestrator import _build_direct_content
    content = _build_direct_content(
        "Is this good?", {"text": "hello"}, ["text"], framing="claim"
    )
    assert isinstance(content, str)
    assert "Claim: Is this good?" in content
    assert "text: hello" in content


def test_build_direct_content_text_placeholders_substituted():
    from cadenza.orchestrator import _build_direct_content
    content = _build_direct_content(
        "Does '{text}' mention pets?",
        {"text": "I have a dog"},
        ["text"],
        framing="claim",
    )
    assert isinstance(content, str)
    assert "Does 'I have a dog' mention pets?" in content


def test_build_direct_content_inline_single_image_placeholder():
    from cadenza.orchestrator import _build_direct_content
    from cadenza.adapters.content_types import ImageContent, TextContent

    doc = {"images": _make_pil("blue")}
    parts = _build_direct_content(
        "The image depicts shoes. {images}",
        doc, ["images"], framing="claim",
    )
    assert isinstance(parts, list)
    # Expected: [Text("The image depicts shoes."), Text("[Image: images]"), ImageContent]
    texts = [p.text for p in parts if isinstance(p, TextContent)]
    assert any("The image depicts shoes" in t for t in texts)
    assert any("[Image: images]" in t for t in texts)
    assert any(isinstance(p, ImageContent) for p in parts)


def test_build_direct_content_inline_two_image_placeholders_order():
    from cadenza.orchestrator import _build_direct_content
    from cadenza.adapters.content_types import ImageContent, TextContent

    doc = {
        "left_images": _make_pil("red"),
        "right_images": _make_pil("green"),
        "left_name": "sneakers",
        "right_name": "shirt",
    }
    instruction = (
        "Same color? "
        "first product is {left_name}, image: {left_images}. "
        "second product is {right_name}, image: {right_images}"
    )
    parts = _build_direct_content(
        instruction, doc,
        ["left_name", "left_images", "right_name", "right_images"],
        framing="claim",
    )
    assert isinstance(parts, list)
    # Expect interleaved structure: text(first product is sneakers, image:),
    # [Image: left_images], image, text(second product is shirt, image:),
    # [Image: right_images], image.
    labels = [p.text for p in parts if isinstance(p, TextContent)]
    images = [p for p in parts if isinstance(p, ImageContent)]
    assert len(images) == 2
    # Label order: left_images appears before right_images
    label_positions = [i for i, p in enumerate(parts)
                       if isinstance(p, TextContent) and "[Image:" in p.text]
    assert len(label_positions) == 2
    # Image immediately follows its label
    for pos in label_positions:
        assert isinstance(parts[pos + 1], ImageContent)
    # first label is left_images, second is right_images
    assert "[Image: left_images]" == parts[label_positions[0]].text
    assert "[Image: right_images]" == parts[label_positions[1]].text
    # Substituted text fields preserved
    assert any("sneakers" in t for t in labels)
    assert any("shirt" in t for t in labels)


def test_direct_join_uses_structured_left_right_message():
    l1 = pd.DataFrame({"val": ["puma-shoe"], "images": ["/tmp/does/not/exist.jpg"]})
    l2 = pd.DataFrame({"val": ["puma-shirt"], "images": ["/tmp/nope.jpg"]})
    model = _mock_direct_model(["True"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=100))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    joined, stats = orch.sem_join(
        l1, l2, "same brand",
        left_on_map={"val": "val", "images": "images"},
        right_on_map={"val": "val", "images": "images"},
        cadenza_config=cfg,
    )

    assert stats.get("direct_exec") is True
    # One True response → one matched pair in the cartesian of 1×1
    assert len(joined) == 1
    # Sanity: system prompt mentions LEFT/RIGHT framing
    call_args = model.generate.call_args[0][0]
    assert len(call_args) == 1  # one prompt for 1 cartesian pair
    sys_msg = call_args[0][0]
    assert "LEFT" in sys_msg.content and "RIGHT" in sys_msg.content
    user_parts = call_args[0][1].content
    # The user message body should be a list (structured multimodal parts)
    assert isinstance(user_parts, list)
    texts = [p.text for p in user_parts if hasattr(p, "text")]
    assert any("LEFT RECORD" in t for t in texts)
    assert any("RIGHT RECORD" in t for t in texts)
    assert any("JOIN CONDITION" in t for t in texts)


def test_direct_join_skipped_when_threshold_low():
    l1 = pd.DataFrame({"val": ["a", "b"]})
    l2 = pd.DataFrame({"val": ["c", "d"]})
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=0))

    # sem_filter is the fallback; mock it to return empty so we can detect the route.
    matched = pd.DataFrame({"left_val": [], "right_val": [], TRACK_ID_COL: []})
    orch = _make_orchestrator(pd.DataFrame(), default_lm=None)
    with patch.object(orch, "sem_filter", return_value=(matched, {})) as mock_f, \
         patch.object(orch, "_direct_join") as mock_dj:
        orch.sem_join(
            l1, l2, "match",
            left_on_map={"val": "val"}, right_on_map={"val": "val"},
            cadenza_config=cfg,
        )
        mock_f.assert_called_once()
        mock_dj.assert_not_called()


def test_build_direct_content_repeated_image_placeholder_each_spliced():
    from cadenza.orchestrator import _build_direct_content
    from cadenza.adapters.content_types import ImageContent, TextContent

    doc = {"img": _make_pil("red"), "name": "widget"}
    instruction = "Look at {img}. Now look at {img} again."
    parts = _build_direct_content(
        instruction, doc, ["img", "name"], framing="claim",
    )
    assert isinstance(parts, list)
    # Two ImageContent parts — one per {img} occurrence.
    assert sum(isinstance(p, ImageContent) for p in parts) == 2
    # Each image preceded by its [Image: img] label.
    label_positions = [i for i, p in enumerate(parts)
                       if isinstance(p, TextContent) and p.text == "[Image: img]"]
    assert len(label_positions) == 2
    for pos in label_positions:
        assert isinstance(parts[pos + 1], ImageContent)


def test_build_direct_content_unreferenced_image_appended():
    from cadenza.orchestrator import _build_direct_content
    from cadenza.adapters.content_types import ImageContent, TextContent

    doc = {"img": _make_pil("red"), "name": "widget"}
    # Instruction references only name, not img.
    parts = _build_direct_content(
        "Describe {name}", doc, ["name", "img"], framing="claim",
    )
    assert isinstance(parts, list)
    labels = [p.text for p in parts if isinstance(p, TextContent)]
    assert any("[Image: img]" in t for t in labels)
    assert sum(isinstance(p, ImageContent) for p in parts) == 1
    assert any("widget" in t for t in labels)


# ── T-ORCH-16: sem_extract ────────────────────────────────────────────────


def test_orch_16_extract_adds_output_columns():
    df = pd.DataFrame({"text": ["The product is great", "Terrible service"]})
    model = _mock_direct_model([
        '{"sentiment": "positive", "rating": "5"}',
        '{"sentiment": "negative", "rating": "1"}',
    ])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    result, _ = orch.sem_extract(
        df, input_cols=["text"],
        output_cols={"topic": None},
        cadenza_config=cfg,
    )

    assert result.at[0, "topic"] == "AI"


def test_orch_16_extract_no_model_raises():
    df = pd.DataFrame({"text": ["hello"]})
    cfg = CadenzaConfig(common=CommonConfig())

    orch = _make_orchestrator(pd.DataFrame())
    with pytest.raises(ValueError, match="sem_extract requires"):
        orch.sem_extract(df, ["text"], {"f": None}, cadenza_config=cfg)


# ── T-ORCH-17: sem_agg ──────────────────────────────────────────────────


def test_orch_17_agg_produces_single_row():
    df = pd.DataFrame({"text": ["doc1", "doc2", "doc3"]})
    model = _mock_direct_model(["Summary of all documents"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    result, _ = orch.sem_agg("Summarize", df, cols=["text"], cadenza_config=cfg)

    assert len(result) == 1
    assert result.at[0, "_output"] == "final summary"
    assert call_count[0] >= 2  # at least 2 levels of aggregation


def test_orch_17_agg_no_model_raises():
    df = pd.DataFrame({"text": ["a"]})
    cfg = CadenzaConfig(common=CommonConfig())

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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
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
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    result, _ = orch.sem_topk("best", df, k=2, cadenza_config=cfg)

    assert "id" in result.columns
    assert "text" in result.columns


def test_orch_18_topk_naive_for_small_n():
    """N<=3 uses naive all-pairs voting."""
    df = pd.DataFrame({"text": ["a", "b", "c"]})
    # 3 pairs: (a,b), (a,c), (b,c) → "Document 2" always wins → c wins
    model = _mock_direct_model(["Document 2", "Document 2", "Document 2"])
    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))

    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)
    result, _ = orch.sem_topk("best", df, k=1, cols=["text"], cadenza_config=cfg)

    assert len(result) == 1
    # "c" should win (most votes from "Document 2" choices)
    assert result.at[0, "text"] == "c"


def test_orch_18_topk_no_model_raises():
    df = pd.DataFrame({"text": ["a"]})
    cfg = CadenzaConfig(common=CommonConfig())

    orch = _make_orchestrator(pd.DataFrame())
    with pytest.raises(ValueError, match="sem_topk requires"):
        orch.sem_topk("best", df, k=1, cadenza_config=cfg)


# ── T-ORCH-19: _resolve_seed_indices ──────────────────────────────────────────

def test_resolve_seed_indices_single_key_match():
    df = pd.DataFrame({"id": [10, 20, 30], "city": ["A", "B", "C"]})
    resolved = CadenzaOrchestrator._resolve_seed_indices(
        df, [{"id": 20}, {"id": 30}]
    )
    assert resolved == [1, 2]


def test_resolve_seed_indices_multi_key_and_semantics():
    df = pd.DataFrame({
        "city": ["A", "A", "B"],
        "cat": ["x", "y", "x"],
    })
    resolved = CadenzaOrchestrator._resolve_seed_indices(
        df, [{"city": "A", "cat": "y"}]
    )
    assert resolved == [1]


def test_resolve_seed_indices_no_match_raises():
    df = pd.DataFrame({"id": [1, 2]})
    with pytest.raises(ValueError, match="no row matched"):
        CadenzaOrchestrator._resolve_seed_indices(df, [{"id": 99}])


def test_resolve_seed_indices_missing_column_raises():
    df = pd.DataFrame({"id": [1, 2]})
    with pytest.raises(ValueError, match="column 'missing' not in df"):
        CadenzaOrchestrator._resolve_seed_indices(df, [{"missing": 1}])


def test_resolve_seed_indices_empty_dict_raises():
    df = pd.DataFrame({"id": [1, 2]})
    with pytest.raises(ValueError, match="is empty"):
        CadenzaOrchestrator._resolve_seed_indices(df, [{}])


def test_resolve_seed_indices_non_dict_raises():
    df = pd.DataFrame({"id": [1, 2]})
    with pytest.raises(TypeError, match="must be a dict"):
        CadenzaOrchestrator._resolve_seed_indices(df, [42])  # type: ignore[list-item]


def test_resolve_seed_indices_none_and_empty_return_empty():
    df = pd.DataFrame({"id": [1]})
    assert CadenzaOrchestrator._resolve_seed_indices(df, None) == []
    assert CadenzaOrchestrator._resolve_seed_indices(df, []) == []


def test_resolve_seed_indices_multi_match_raises():
    df = pd.DataFrame({"city": ["A", "A", "B"]})
    with pytest.raises(ValueError, match="2 rows matched"):
        CadenzaOrchestrator._resolve_seed_indices(df, [{"city": "A"}])


# ── T-ORCH-20: seed injection reaches oracle ─────────────────────────────────

def test_seed_examples_injected_into_oracle_sample():
    """End-to-end: seed rows must appear in the oracle prompt batch.

    Builds a 20-row df, asks for sample_size=5, injects 2 seed rows. A
    uniform random sample of 5-from-20 hits a given pair with
    prob ~3.4%; the seeds exist so we don't rely on that luck.
    """
    df = pd.DataFrame({
        "id": list(range(20)),
        "text": [f"row_{i}" for i in range(20)],
    })
    seeds = [{"id": 17}, {"id": 3}]

    # Mock oracle returns "true" for every prompt so that current_positives
    # trips early_stop_positives and adaptive expansion is skipped.
    oracle = MagicMock()

    def _fake_generate(prompts):
        return GenerateResult(
            outputs=["true"] * len(prompts),
            usage=Usage(),
            model="mock-oracle",
        )
    oracle.generate.side_effect = _fake_generate
    oracle.model = "mock-oracle"

    cfg = CadenzaConfig(
        common=CommonConfig(
            direct_exec_threshold=0,
            sample_size=5,
            oracle_model=oracle,
            scorer_guided_oracle=False,
        ),
    )

    orch = _make_orchestrator(
        pd.DataFrame({TRACK_ID_COL: [], "id": [], "text": []}),
    )
    df_tracked = df.copy()
    df_tracked[TRACK_ID_COL] = df_tracked.index.tolist()
    val, gt = orch._synthesize_filter_validation_data(
        df=df_tracked,
        instruction="dummy",
        cols=["id", "text"],
        config=cfg,
        seed_examples=seeds,
    )

    assert val is not None
    sampled_ids = set(val["id"].tolist())
    assert 17 in sampled_ids, f"seed id 17 missing from sample: {sampled_ids}"
    assert 3 in sampled_ids, f"seed id 3 missing from sample: {sampled_ids}"
    # Sample size is capped at n=5 (seeds displace random picks, not enlarge).
    assert len(val) == 5


def test_seed_examples_oversize_rejected():
    """More seeds than sample_size → ValueError (no silent truncation)."""
    df = pd.DataFrame({"id": list(range(10)), "text": ["x"] * 10})
    seeds = [{"id": i} for i in range(6)]  # 6 seeds vs sample_size=5

    oracle = MagicMock()
    oracle.generate.return_value = GenerateResult(
        outputs=["true"], usage=Usage(), model="m",
    )
    oracle.model = "m"

    cfg = CadenzaConfig(common=CommonConfig(
        direct_exec_threshold=0, sample_size=5, oracle_model=oracle,
        scorer_guided_oracle=False,
    ))
    orch = _make_orchestrator(pd.DataFrame({TRACK_ID_COL: [], "id": [], "text": []}))
    df_tracked = df.copy()
    df_tracked[TRACK_ID_COL] = df_tracked.index.tolist()

    with pytest.raises(ValueError, match="sample_size=5"):
        orch._synthesize_filter_validation_data(
            df=df_tracked, instruction="x", cols=["id"],
            config=cfg, seed_examples=seeds,
        )


def test_seed_examples_direct_exec_warns(caplog):
    """direct_exec bypasses BO → seeds ignored → warning emitted."""
    df = pd.DataFrame({"id": [1, 2, 3], "text": ["a", "b", "c"]})
    # Pipeline engine result doesn't matter — direct_exec doesn't call it.
    model = _mock_direct_model(["true", "false", "true"])

    cfg = CadenzaConfig(common=CommonConfig(direct_exec_threshold=1000))
    orch = _make_orchestrator(pd.DataFrame(), default_lm=model)

    import logging as _logging
    with caplog.at_level(_logging.WARNING, logger="cadenza.orchestrator"):
        orch.sem_filter(
            "keep rows", df, cadenza_config=cfg,
            seed_examples=[{"id": 1}],
        )
    assert any(
        "direct_exec" in r.getMessage() and "ignored" in r.getMessage()
        for r in caplog.records
    ), f"no direct_exec seed warning in logs: {[r.getMessage() for r in caplog.records]}"
