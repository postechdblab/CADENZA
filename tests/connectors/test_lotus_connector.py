"""
Tests for connectors.lotus — LotusConnector and LotusLMAdapter.

These tests use mock objects to simulate LOTUS, so they run without
a real LOTUS installation.
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from cadenza.adapters.types import GenerateResult, Message, Usage
from cadenza.common.config import CadenzaConfig, CommonConfig, LogicalConfig
from cadenza.connectors.lotus import (
    LotusConnector,
    LotusLMAdapter,
    _parse_join_cols,
    _parse_lotus_cols,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@dataclass
class _FakeLMOutput:
    outputs: list[str]
    logprobs: Any = None


class _FakeLM:
    """Mimics the public surface of ``lotus.models.LM``."""

    def __init__(self, model: str = "gpt-4o-mini", max_batch_size: int = 64):
        self.model = model
        self.max_batch_size = max_batch_size
        self.stats = MagicMock()
        self.stats.physical_usage = MagicMock(
            prompt_tokens=10, completion_tokens=5, total_tokens=15, total_cost=0.001,
        )

    def __call__(self, messages, show_progress_bar=True, **kwargs):
        return _FakeLMOutput(outputs=["response"] * len(messages))


@pytest.fixture
def fake_lm():
    return _FakeLM()


@pytest.fixture
def adapter(fake_lm):
    return LotusLMAdapter(fake_lm)


# ── LotusLMAdapter ───────────────────────────────────────────────────────────


class TestLotusLMAdapter:
    def test_model_property(self, adapter, fake_lm):
        assert adapter.model == fake_lm.model

    def test_max_batch_size_property(self, adapter, fake_lm):
        assert adapter.max_batch_size == fake_lm.max_batch_size

    def test_generate_basic(self, adapter):
        batch = [
            [Message(role="user", content="Hello")],
            [Message(role="user", content="World")],
        ]
        result = adapter.generate(batch)
        assert isinstance(result, GenerateResult)
        assert len(result.outputs) == 2
        assert result.model == "gpt-4o-mini"

    def test_generate_converts_messages_to_dicts(self):
        calls = []

        class _CaptureLM(_FakeLM):
            def __call__(self, messages, **kwargs):
                calls.append(messages)
                return super().__call__(messages, **kwargs)

        lm = _CaptureLM()
        adapter = LotusLMAdapter(lm)

        batch = [
            [
                Message(role="system", content="You are helpful."),
                Message(role="user", content="Hi"),
            ]
        ]
        adapter.generate(batch)

        assert len(calls) == 1
        assert calls[0][0][0] == {"role": "system", "content": "You are helpful."}
        assert calls[0][0][1] == {"role": "user", "content": "Hi"}

    def test_generate_usage_extraction(self, adapter):
        batch = [[Message(role="user", content="test")]]
        result = adapter.generate(batch)
        assert result.usage.prompt_tokens == 10
        assert result.usage.completion_tokens == 5
        assert result.usage.cost == 0.001

    def test_generate_no_stats(self):
        lm = _FakeLM()
        lm.stats = None
        adapter = LotusLMAdapter(lm)
        batch = [[Message(role="user", content="test")]]
        result = adapter.generate(batch)
        assert result.usage.prompt_tokens == 0


# ── _parse_lotus_cols ─────────────────────────────────────────────────────────


class TestParseCols:
    def test_single_col(self):
        assert _parse_lotus_cols("Is {text} positive?") == ["text"]

    def test_multiple_cols(self):
        assert _parse_lotus_cols("{text} and {rating}") == ["text", "rating"]

    def test_no_cols(self):
        assert _parse_lotus_cols("no columns here") == []

    def test_repeated_col(self):
        assert _parse_lotus_cols("{a} vs {a}") == ["a", "a"]


# ── _parse_join_cols ──────────────────────────────────────────────────────────


class TestParseJoinCols:
    def test_explicit_markers(self):
        left_df = pd.DataFrame({"name": ["a"]})
        right_df = pd.DataFrame({"category": ["b"]})
        left_map, right_map = _parse_join_cols(
            "{name:left} belongs to {category:right}", left_df, right_df
        )
        assert left_map == {"name": "name:left"}
        assert right_map == {"category": "category:right"}

    def test_auto_detect(self):
        left_df = pd.DataFrame({"article": ["a"]})
        right_df = pd.DataFrame({"category": ["b"]})
        left_map, right_map = _parse_join_cols(
            "the {article} belongs to {category}", left_df, right_df
        )
        assert left_map == {"article": "article"}
        assert right_map == {"category": "category"}

    def test_ambiguous_col_excluded(self):
        """Column present in both DataFrames → not auto-assigned."""
        left_df = pd.DataFrame({"name": ["a"]})
        right_df = pd.DataFrame({"name": ["b"]})
        left_map, right_map = _parse_join_cols("{name} matches", left_df, right_df)
        assert left_map == {}
        assert right_map == {}


# ── LotusConnector ────────────────────────────────────────────────────────────


def _make_fake_lotus_modules():
    """Create minimal mock modules that simulate ``import lotus``."""
    lotus_mod = types.ModuleType("lotus")
    lotus_mod.settings = MagicMock()
    lotus_mod.settings.lm = _FakeLM()
    lotus_mod.settings.helper_lm = None
    lotus_mod.logger = MagicMock()
    lotus_mod.nl_expression = MagicMock()
    lotus_mod.nl_expression.parse_cols = lambda instr: _parse_lotus_cols(instr)
    lotus_mod.nl_expression.nle2str = lambda instr, cols: instr
    lotus_mod.models = MagicMock()

    # sem_ops module with real accessor classes
    sem_filter_mod = types.ModuleType("lotus.sem_ops.sem_filter")
    sem_map_mod = types.ModuleType("lotus.sem_ops.sem_map")
    sem_join_mod = types.ModuleType("lotus.sem_ops.sem_join")

    class FakeSemFilterDataframe:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, user_instruction, **kwargs):
            return self._obj.copy()

    class FakeSemMapDataframe:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, user_instruction, **kwargs):
            out = self._obj.copy()
            out[kwargs.get("suffix", "_map")] = "original"
            return out

    class FakeSemJoinDataframe:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, other, join_instruction, **kwargs):
            return pd.DataFrame()

    class FakeSemExtractDataFrame:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, input_cols, output_cols, **kwargs):
            out = self._obj.copy()
            for col_name in output_cols:
                out[col_name] = "original"
            return out

    class FakeSemAggDataframe:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, user_instruction, all_cols=False, suffix="_output",
                     group_by=None, **kwargs):
            return pd.DataFrame({suffix: ["original_agg"]})

    class FakeSemTopKDataframe:
        def __init__(self, obj):
            self._obj = obj

        def __call__(self, user_instruction, K, **kwargs):
            return self._obj.head(K).copy()

    sem_filter_mod.SemFilterDataframe = FakeSemFilterDataframe
    sem_map_mod.SemMapDataframe = FakeSemMapDataframe
    sem_join_mod.SemJoinDataframe = FakeSemJoinDataframe

    sem_extract_mod = types.ModuleType("lotus.sem_ops.sem_extract")
    sem_agg_mod = types.ModuleType("lotus.sem_ops.sem_agg")
    sem_topk_mod = types.ModuleType("lotus.sem_ops.sem_topk")

    sem_extract_mod.SemExtractDataFrame = FakeSemExtractDataFrame
    sem_agg_mod.SemAggDataframe = FakeSemAggDataframe
    sem_topk_mod.SemTopKDataframe = FakeSemTopKDataframe

    # Register submodules
    sem_ops_mod = types.ModuleType("lotus.sem_ops")
    lotus_mod.sem_ops = sem_ops_mod

    modules = {
        "lotus": lotus_mod,
        "lotus.settings": lotus_mod.settings,
        "lotus.models": lotus_mod.models,
        "lotus.sem_ops": sem_ops_mod,
        "lotus.sem_ops.sem_filter": sem_filter_mod,
        "lotus.sem_ops.sem_map": sem_map_mod,
        "lotus.sem_ops.sem_join": sem_join_mod,
        "lotus.sem_ops.sem_extract": sem_extract_mod,
        "lotus.sem_ops.sem_agg": sem_agg_mod,
        "lotus.sem_ops.sem_topk": sem_topk_mod,
    }
    return modules


class TestLotusConnectorLifecycle:
    def test_is_available_when_lotus_missing(self):
        conn = LotusConnector()
        with patch.dict(sys.modules, {"lotus": None}):
            assert conn.is_available() is False

    def test_name(self):
        conn = LotusConnector()
        assert conn.name == "lotus"

    def test_installed_initially_false(self):
        conn = LotusConnector()
        assert conn.installed is False

    def test_install_uninstall_cycle(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector()
            assert conn.is_available() is True

            conn.install()
            assert conn.installed is True

            # Check that __call__ was replaced
            Filter = mods["lotus.sem_ops.sem_filter"].SemFilterDataframe
            assert Filter.__call__ is not conn._originals["filter"]

            conn.uninstall()
            assert conn.installed is False

            # Check that __call__ was restored
            assert Filter.__call__ is conn._originals.get("filter", Filter.__call__)

    def test_double_install_warns(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector()
            conn.install()
            with patch("cadenza.connectors.lotus.logger") as mock_logger:
                conn.install()
                mock_logger.warning.assert_called()
            conn.uninstall()

    def test_uninstall_without_install_warns(self):
        conn = LotusConnector()
        with patch("cadenza.connectors.lotus.logger") as mock_logger:
            conn.uninstall()
            mock_logger.warning.assert_called()


class TestLotusConnectorRouting:
    """Test that patched methods route to Cadenza or fall back correctly."""

    def test_filter_fallback_when_orchestrator_none(self):
        """When orchestrator cannot be built, fall back to original LOTUS."""
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=False)
            conn.install()

            # Force orchestrator to None
            conn._orchestrator = None
            conn._get_orchestrator = lambda: None

            Filter = mods["lotus.sem_ops.sem_filter"].SemFilterDataframe
            df = pd.DataFrame({"text": ["hello", "world"]})
            accessor = Filter(df)
            result = accessor("Is {text} good?")
            # Should return original df (fallback)
            assert len(result) == 2
            conn.uninstall()

    def test_filter_routes_to_cadenza(self):
        """When orchestrator is available, calls go through Cadenza."""
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0  # always optimise

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            # Mock orchestrator
            mock_orch = MagicMock()
            filtered_df = pd.DataFrame({"text": ["hello"]})
            mock_orch.sem_filter.return_value = (filtered_df, {"cadenza": True})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Filter = mods["lotus.sem_ops.sem_filter"].SemFilterDataframe
            df = pd.DataFrame({"text": ["hello", "world"]})
            accessor = Filter(df)
            result = accessor("Is {text} good?")

            mock_orch.sem_filter.assert_called_once()
            assert len(result) == 1
            conn.uninstall()

    def test_map_routes_to_cadenza(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            mapped_df = pd.DataFrame({"text": ["a", "b"], "_map": ["x", "y"]})
            mock_orch.sem_map.return_value = (mapped_df, {"cadenza": True})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Map = mods["lotus.sem_ops.sem_map"].SemMapDataframe
            df = pd.DataFrame({"text": ["a", "b"]})
            accessor = Map(df)
            result = accessor("Summarise {text}")

            mock_orch.sem_map.assert_called_once()
            conn.uninstall()

    def test_join_routes_to_cadenza(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            joined_df = pd.DataFrame({"article": ["a"], "category": ["c"]})
            mock_orch.sem_join.return_value = (joined_df, {"cadenza": True})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Join = mods["lotus.sem_ops.sem_join"].SemJoinDataframe
            df1 = pd.DataFrame({"article": ["a", "b"]})
            df2 = pd.DataFrame({"category": ["c", "d"]})
            accessor = Join(df1)
            result = accessor(df2, "the {article} belongs to {category}")

            mock_orch.sem_join.assert_called_once()
            conn.uninstall()

    def test_filter_return_stats(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            mock_orch.sem_filter.return_value = (pd.DataFrame(), {"total": 1})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Filter = mods["lotus.sem_ops.sem_filter"].SemFilterDataframe
            df = pd.DataFrame({"text": ["a"]})
            accessor = Filter(df)
            result = accessor("Is {text} good?", return_stats=True)

            assert isinstance(result, tuple)
            assert result[1] == {"total": 1}
            conn.uninstall()


class TestLotusConnectorConfig:
    def test_auto_wrap_lm(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=True)
            config = conn._resolve_config()

            assert config.logical.planning_model is not None
            assert isinstance(config.logical.planning_model, LotusLMAdapter)
            assert config.common.direct_exec_model is not None
            assert config.common.oracle_model is not None

    def test_no_auto_wrap(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=False)
            config = conn._resolve_config()

            assert config.logical.planning_model is None
            assert config.common.direct_exec_model is None
            assert config.common.oracle_model is None

    def test_auto_wrap_no_lm_set(self):
        mods = _make_fake_lotus_modules()
        mods["lotus"].settings.lm = None
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=True)
            config = conn._resolve_config()
            assert config.logical.planning_model is None

    def test_custom_config_preserved(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            custom = CadenzaConfig.default()
            custom.common.sample_size = 42
            conn = LotusConnector(cadenza_config=custom, auto_wrap_lm=True)
            config = conn._resolve_config()
            assert config.common.sample_size == 42


class TestLotusConnectorNewOps:
    """Test extract, agg, topk connector routing."""

    def test_extract_routes_to_cadenza(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            extracted_df = pd.DataFrame({"text": ["a"], "sentiment": ["pos"]})
            mock_orch.sem_extract.return_value = (extracted_df, {"cadenza": True})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Extract = mods["lotus.sem_ops.sem_extract"].SemExtractDataFrame
            df = pd.DataFrame({"text": ["a", "b"]})
            accessor = Extract(df)
            result = accessor(["text"], {"sentiment": "positive/negative"})

            mock_orch.sem_extract.assert_called_once()
            assert "sentiment" in result.columns
            conn.uninstall()

    def test_extract_fallback_when_orchestrator_none(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=False)
            conn.install()

            conn._orchestrator = None
            conn._get_orchestrator = lambda: None

            Extract = mods["lotus.sem_ops.sem_extract"].SemExtractDataFrame
            df = pd.DataFrame({"text": ["a"]})
            accessor = Extract(df)
            result = accessor(["text"], {"mood": None})

            assert "mood" in result.columns
            assert result.at[0, "mood"] == "original"
            conn.uninstall()

    def test_agg_routes_to_cadenza(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            agg_df = pd.DataFrame({"_output": ["summary"]})
            mock_orch.sem_agg.return_value = (agg_df, {"cadenza": True})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            Agg = mods["lotus.sem_ops.sem_agg"].SemAggDataframe
            df = pd.DataFrame({"text": ["a", "b", "c"]})
            accessor = Agg(df)
            result = accessor("Summarize {text}")

            mock_orch.sem_agg.assert_called_once()
            assert len(result) == 1
            conn.uninstall()

    def test_agg_fallback_when_orchestrator_none(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=False)
            conn.install()

            conn._orchestrator = None
            conn._get_orchestrator = lambda: None

            Agg = mods["lotus.sem_ops.sem_agg"].SemAggDataframe
            df = pd.DataFrame({"text": ["a", "b"]})
            accessor = Agg(df)
            result = accessor("Summarize")

            assert "_output" in result.columns
            assert result.at[0, "_output"] == "original_agg"
            conn.uninstall()

    def test_topk_routes_to_cadenza(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            topk_df = pd.DataFrame({"title": ["best"]})
            mock_orch.sem_topk.return_value = (topk_df, {"k": 1})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            TopK = mods["lotus.sem_ops.sem_topk"].SemTopKDataframe
            df = pd.DataFrame({"title": ["a", "b", "c"]})
            accessor = TopK(df)
            result = accessor("Best {title}", 1)

            mock_orch.sem_topk.assert_called_once()
            assert len(result) == 1
            conn.uninstall()

    def test_topk_fallback_when_orchestrator_none(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector(auto_wrap_lm=False)
            conn.install()

            conn._orchestrator = None
            conn._get_orchestrator = lambda: None

            TopK = mods["lotus.sem_ops.sem_topk"].SemTopKDataframe
            df = pd.DataFrame({"title": ["a", "b", "c"]})
            accessor = TopK(df)
            result = accessor("Best {title}", 2)

            assert len(result) == 2
            conn.uninstall()

    def test_topk_return_stats(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            config = CadenzaConfig.default()
            config.common.direct_exec_threshold = 0

            conn = LotusConnector(cadenza_config=config, auto_wrap_lm=False)
            conn.install()

            mock_orch = MagicMock()
            mock_orch.sem_topk.return_value = (pd.DataFrame({"a": [1]}), {"k": 1})
            conn._orchestrator = mock_orch
            conn._get_orchestrator = lambda: mock_orch

            TopK = mods["lotus.sem_ops.sem_topk"].SemTopKDataframe
            df = pd.DataFrame({"title": ["a", "b"]})
            accessor = TopK(df)
            result = accessor("Best {title}", 1, return_stats=True)

            assert isinstance(result, tuple)
            assert result[1] == {"k": 1}
            conn.uninstall()

    def test_install_patches_all_six_ops(self):
        mods = _make_fake_lotus_modules()
        with patch.dict(sys.modules, mods):
            conn = LotusConnector()
            conn.install()

            assert "filter" in conn._originals
            assert "map" in conn._originals
            assert "join" in conn._originals
            assert "extract" in conn._originals
            assert "agg" in conn._originals
            assert "topk" in conn._originals

            conn.uninstall()
