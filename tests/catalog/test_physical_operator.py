"""
Milestone 2 — Infrastructure tests for physical_operator.py

Tests use mocks only (no real models loaded).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    Backend,
    BinaryStage,
    EnrichmentStage,
    FnBackend,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
    Stage,
    _constant_router,
    _score_to_stage,
    build_param_space,
)
from cadenza.common.params import FloatParamSpec


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_rm(output_df: pd.DataFrame | None = None):
    """Create a mock resource manager."""
    resource = MagicMock()
    resource.predict_batch.return_value = output_df if output_df is not None else pd.DataFrame()
    rm = MagicMock()
    rm.get.return_value = resource
    return rm


def _make_score_stage(score_col: str = "score", spec: str = "dummy") -> ScoreStage:
    return ScoreStage(
        role="specialized",
        backend=ResourceBackend(spec=spec),
        score_col=score_col,
    )


def _make_binary_stage(output_col: str = "output", spec: str = "dummy") -> BinaryStage:
    return BinaryStage(
        role="specialized",
        backend=ResourceBackend(spec=spec),
        output_col=output_col,
    )


def _make_always_stage(spec: str = "dummy_gp") -> AlwaysStage:
    return AlwaysStage(
        role="general_purpose",
        backend=ResourceBackend(spec=spec),
    )


# ── build_param_space ─────────────────────────────────────────────────────────

class TestBuildParamSpace:
    def test_mixed_stages(self):
        """ScoreStage + BinaryStage + AlwaysStage → router_p0,p1 + cascade_t0,t1."""
        stages = [
            _make_score_stage(),
            _make_binary_stage(),
            _make_always_stage(),
        ]
        ps = build_param_space(stages)
        assert set(ps.keys()) == {"router_p0", "router_p1", "cascade_t0", "cascade_t1"}
        assert ps["router_p0"] == FloatParamSpec(low=-5.0, high=5.0)
        assert ps["cascade_t0"] == FloatParamSpec(low=0.0, high=1.0)

    def test_always_only(self):
        """Single AlwaysStage → no params at all."""
        stages = [_make_always_stage()]
        ps = build_param_space(stages)
        assert ps == {}

    def test_score_then_always(self):
        """ScoreStage → AlwaysStage → router_p0 + cascade_t0 only."""
        stages = [_make_score_stage(), _make_always_stage()]
        ps = build_param_space(stages)
        assert set(ps.keys()) == {"router_p0", "cascade_t0"}

    def test_no_cascade_param_for_last_stage(self):
        """Last stage never gets cascade_t, regardless of type."""
        # ScoreStage as last (abnormal, but tests the rule)
        stages_raw = [
            _make_score_stage(),
            _make_score_stage(),  # last — no cascade_t for this
        ]
        # Override last to not be AlwaysStage just to test build_param_space rule
        ps = build_param_space(stages_raw)
        # cascade_t1 should NOT exist (last stage excluded)
        assert "cascade_t1" not in ps
        assert "cascade_t0" in ps

    def test_router_param_count(self):
        """n stages → n-1 router params."""
        stages = [_make_score_stage(), _make_binary_stage(), _make_always_stage()]
        ps = build_param_space(stages)
        router_params = [k for k in ps if k.startswith("router_p")]
        assert len(router_params) == 2  # n-1 = 3-1


# ── _score_to_stage ───────────────────────────────────────────────────────────

class TestScoreToStage:
    def test_single_stage_always_zero(self):
        """1 stage (no logits) → all rows get stage 0."""
        result = _score_to_stage(np.array([0.1, 0.9, 0.5]), logits=[])
        np.testing.assert_array_equal(result, [0, 0, 0])

    def test_higher_score_gets_higher_stage(self):
        """Higher complexity score → higher stage index (more general-purpose)."""
        # equal logits: thresholds at ~1/3 and ~2/3 percentile
        result = _score_to_stage(np.array([0.9, 0.5, 0.1]), logits=[0.0, 0.0])
        # 0.9 has highest percentile → highest stage
        # 0.1 has lowest percentile → lowest stage
        assert result[0] >= result[1] >= result[2]

    def test_equal_logits_distributes_evenly(self):
        """logits=[0.0] → roughly 50/50 split across 2 stages."""
        np.random.seed(42)
        n = 1000
        scores = np.random.rand(n)
        result = _score_to_stage(scores, logits=[0.0])
        # Each stage should get ~50% ± 5%
        frac_stage0 = (result == 0).mean()
        assert 0.45 <= frac_stage0 <= 0.55

    def test_high_logit_concentrates_on_stage0(self):
        """Very high router_p0 → nearly all rows start at stage 0."""
        n = 100
        scores = np.linspace(0, 1, n)
        result = _score_to_stage(scores, logits=[5.0])  # huge logit → probs ≈ [1, 0]
        frac_stage0 = (result == 0).mean()
        assert frac_stage0 > 0.95

    def test_low_logit_concentrates_on_stage1(self):
        """Very low router_p0 → nearly all rows start at stage 1."""
        n = 100
        scores = np.linspace(0, 1, n)
        result = _score_to_stage(scores, logits=[-5.0])  # probs ≈ [0, 1]
        frac_stage1 = (result == 1).mean()
        assert frac_stage1 > 0.95

    def test_empty_input(self):
        result = _score_to_stage(np.array([]), logits=[0.0])
        assert len(result) == 0

    def test_output_in_valid_range(self):
        """All stage indices must be in [0, n_stages-1]."""
        scores = np.random.rand(50)
        result = _score_to_stage(scores, logits=[1.0, -1.0])
        assert result.min() >= 0
        assert result.max() <= 2


# ── Stage.cascadable ──────────────────────────────────────────────────────────

class TestStageCascadable:
    def test_score_stage_is_cascadable(self):
        assert _make_score_stage().cascadable is True

    def test_binary_stage_is_cascadable(self):
        assert _make_binary_stage().cascadable is True

    def test_always_stage_is_not_cascadable(self):
        assert _make_always_stage().cascadable is False


# ── Stage backends ────────────────────────────────────────────────────────────

class TestStageBackends:
    def test_resource_backend_calls_rm(self):
        """ResourceBackend → rm.get(spec).predict_batch called."""
        out = pd.DataFrame({"score": [0.9]})
        rm = _make_rm(output_df=out)

        stage = ScoreStage(
            role="specialized",
            backend=ResourceBackend(spec="my_spec"),
            score_col="score",
            output_col_map={},
        )
        df = pd.DataFrame({"input": ["hello"]})
        result_df, quality = stage.run(df, params={}, rm=rm)

        rm.get.assert_called_once_with("my_spec")
        rm.get.return_value.predict_batch.assert_called_once()

    def test_fn_backend_calls_fn_not_rm(self):
        """FnBackend → fn called; rm never touched."""
        fn_output = pd.DataFrame({"output": ["parsed result"]})
        fn = MagicMock(return_value=fn_output)
        rm = MagicMock()

        stage = BinaryStage(
            role="specialized",
            backend=FnBackend(fn=fn),
            output_col="output",
        )
        df = pd.DataFrame({"input": ["hello"]})
        stage.run(df, params={}, rm=rm)

        fn.assert_called_once()
        rm.get.assert_not_called()

    def test_fn_backend_receives_prepared_df(self):
        """FnBackend fn receives df after input_col_map is applied."""
        received = {}

        def capturing_fn(df):
            received["cols"] = list(df.columns)
            return df.rename(columns={"text": "output"})

        stage = BinaryStage(
            role="specialized",
            backend=FnBackend(fn=capturing_fn),
            output_col="output",
            input_col_map={"input": "text"},  # rename before calling fn
        )
        df = pd.DataFrame({"input": ["hello"]})
        stage.run(df, params={}, rm=MagicMock())
        assert "text" in received["cols"]
        assert "input" not in received["cols"]


# ── prepare_input_fn ──────────────────────────────────────────────────────────

class TestPrepareInputFn:
    def test_prepare_input_fn_called_with_params(self):
        """prepare_input_fn receives (df, params) and its output is passed to backend."""
        captured = {}

        def prep_fn(df, params):
            captured["params"] = params
            return df.assign(candidate_labels=[params.get("labels", [])] * len(df))

        backend_out = pd.DataFrame({"top_label": ["A"], "score": [0.9]})
        rm = _make_rm(output_df=backend_out)

        stage = ScoreStage(
            role="specialized",
            backend=ResourceBackend(spec="spec"),
            score_col="score",
            prepare_input_fn=prep_fn,
        )
        df = pd.DataFrame({"input": ["hello"]})
        params = {"labels": ["A", "B"], "cascade_t0": 0.5}
        stage.run(df, params=params, rm=rm)

        assert captured["params"] is params
        assert "labels" in captured["params"]

    def test_input_col_map_applied_before_prepare_input_fn(self):
        """input_col_map rename happens before prepare_input_fn is called."""
        received_cols = {}

        def prep_fn(df, params):
            received_cols["cols"] = list(df.columns)
            return df

        backend_out = pd.DataFrame({"score": [0.8]})
        rm = _make_rm(output_df=backend_out)

        stage = ScoreStage(
            role="specialized",
            backend=ResourceBackend(spec="spec"),
            score_col="score",
            input_col_map={"input": "text"},   # rename first
            prepare_input_fn=prep_fn,           # then prepare_input_fn sees "text"
        )
        df = pd.DataFrame({"input": ["hello"]})
        stage.run(df, params={}, rm=rm)

        assert "text" in received_cols["cols"]
        assert "input" not in received_cols["cols"]


# ── execute() — cascade behavior ──────────────────────────────────────────────

class TestPhysicalOperatorExecute:
    def _make_op(self, score_return: list[float], always_label: str = "gp_result"):
        """Build a 2-stage op: ScoreStage → AlwaysStage with mocked resources."""
        score_rm_output = pd.DataFrame({
            "input": ["text"] * len(score_return),
            "score": score_return,
        })
        gp_rm_output = pd.DataFrame({
            "input": ["text"] * len(score_return),
            "score": [0.99] * len(score_return),
        })

        score_resource = MagicMock()
        score_resource.predict_batch.return_value = score_rm_output
        gp_resource = MagicMock()
        gp_resource.predict_batch.return_value = gp_rm_output

        rm = MagicMock()
        rm.get.side_effect = lambda spec: (
            score_resource if spec == "score_spec" else gp_resource
        )

        stages = [
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec="score_spec"),
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec="gp_spec"),
            ),
        ]
        op = PhysicalOperator(stages=stages, router_fn=_constant_router)
        return op, rm

    def test_cascade_fallback_on_low_quality(self):
        """ScoreStage quality < cascade_t → row falls through to AlwaysStage.

        _score_to_stage is patched to force start_stage=0 so cascade logic
        is tested independently of percentile routing.
        """
        op, rm = self._make_op(score_return=[0.2])  # low quality
        df = pd.DataFrame({"input": ["hello"]})
        params = {"cascade_t0": 0.5, "router_p0": 0.0}

        # Force all rows to start at stage 0 (ScoreStage)
        with patch(
            "cadenza.catalog.physical_operator._score_to_stage",
            return_value=np.array([0]),
        ):
            _, err = op.execute(df, params=params, rm=rm)

        assert err is None
        specs_called = [c.args[0] for c in rm.get.call_args_list]
        assert "score_spec" in specs_called
        assert "gp_spec" in specs_called  # cascade triggered

    def test_high_quality_no_cascade(self):
        """ScoreStage quality >= cascade_t → AlwaysStage NOT called."""
        op, rm = self._make_op(score_return=[0.9])  # high quality
        df = pd.DataFrame({"input": ["hello"]})
        params = {"cascade_t0": 0.5, "router_p0": 0.0}

        with patch(
            "cadenza.catalog.physical_operator._score_to_stage",
            return_value=np.array([0]),
        ):
            _, err = op.execute(df, params=params, rm=rm)

        assert err is None
        specs_called = [c.args[0] for c in rm.get.call_args_list]
        assert "score_spec" in specs_called
        assert "gp_spec" not in specs_called  # no cascade needed

    def test_always_stage_accepts_all(self):
        """AlwaysStage quality is always 1.0 → all rows accepted."""
        stage = _make_always_stage()
        df = pd.DataFrame({"input": ["a", "b", "c"]})
        backend_out = df.copy()
        rm = _make_rm(output_df=backend_out)
        _, quality = stage.run(df, params={}, rm=rm)
        np.testing.assert_array_equal(quality, [1.0, 1.0, 1.0])

    def test_early_exit_when_all_rows_filled(self):
        """All rows resolved at stage 0 → stage 1 never executed."""
        score_resource = MagicMock()
        score_resource.predict_batch.return_value = pd.DataFrame({
            "input": ["a", "b"],
            "score": [0.9, 0.95],  # both above cascade_t
        })
        gp_resource = MagicMock()

        rm = MagicMock()
        rm.get.side_effect = lambda spec: (
            score_resource if spec == "score_spec" else gp_resource
        )
        stages = [
            ScoreStage(role="specialized", backend=ResourceBackend(spec="score_spec"), score_col="score"),
            AlwaysStage(role="general_purpose", backend=ResourceBackend(spec="gp_spec")),
        ]
        op = PhysicalOperator(stages=stages, router_fn=_constant_router)
        df = pd.DataFrame({"input": ["a", "b"]})
        params = {"cascade_t0": 0.5, "router_p0": 0.0}

        # Force all rows to start at stage 0 so early-exit logic is exercised
        with patch(
            "cadenza.catalog.physical_operator._score_to_stage",
            return_value=np.array([0, 0]),
        ):
            op.execute(df, params=params, rm=rm)

        gp_resource.predict_batch.assert_not_called()

    def test_router_skip_stage(self):
        """Rows routed to start_stage=1 skip stage 0 entirely."""
        # Force router to return very high scores so all rows go to stage 1 (AlwaysStage)
        high_router = lambda df: np.full(len(df), 1.0)

        score_resource = MagicMock()
        gp_resource = MagicMock()
        gp_resource.predict_batch.return_value = pd.DataFrame({"input": ["hello"]})

        rm = MagicMock()
        rm.get.side_effect = lambda spec: (
            score_resource if spec == "score_spec" else gp_resource
        )
        stages = [
            ScoreStage(role="specialized", backend=ResourceBackend(spec="score_spec"), score_col="score"),
            AlwaysStage(role="general_purpose", backend=ResourceBackend(spec="gp_spec")),
        ]
        # Very negative logit → almost all rows skip to AlwaysStage
        op = PhysicalOperator(stages=stages, router_fn=lambda df: np.full(len(df), 1.0))
        df = pd.DataFrame({"input": ["hello"]})
        params = {"cascade_t0": 0.5, "router_p0": -5.0}  # logit=-5 → mostly stage 1
        op.execute(df, params=params, rm=rm)

        score_resource.predict_batch.assert_not_called()

    def test_execute_returns_none_on_error(self):
        """Any stage exception → execute() returns (None, traceback_str)."""
        def bad_fn(df):
            raise RuntimeError("model crashed")

        stages = [
            AlwaysStage(role="general_purpose", backend=FnBackend(fn=bad_fn)),
        ]
        op = PhysicalOperator(stages=stages)
        df = pd.DataFrame({"input": ["hello"]})
        result, err = op.execute(df, params={}, rm=MagicMock())
        assert result is None
        assert err is not None
        assert "RuntimeError" in err or "model crashed" in err

    def test_empty_dataframe_returns_empty(self):
        """Empty input df → empty df returned, no stage called."""
        resource = MagicMock()
        rm = MagicMock()
        rm.get.return_value = resource

        stages = [
            ScoreStage(role="specialized", backend=ResourceBackend(spec="s"), score_col="score"),
            AlwaysStage(role="general_purpose", backend=ResourceBackend(spec="g")),
        ]
        op = PhysicalOperator(stages=stages)
        df = pd.DataFrame({"input": []})
        result, err = op.execute(df, params={}, rm=rm)
        assert err is None
        assert len(result) == 0
        resource.predict_batch.assert_not_called()


# ── EnrichmentStage ───────────────────────────────────────────────────────────

class TestEnrichmentStage:
    def _make_enrich(self, new_col: str = "_tag", value: str = "en") -> EnrichmentStage:
        """EnrichmentStage that adds a constant column (FnBackend)."""
        return EnrichmentStage(
            role="specialized",
            backend=FnBackend(fn=lambda df: df.assign(**{new_col: value})),
        )

    def test_enrichment_stage_not_cascadable(self):
        assert self._make_enrich().cascadable is False

    def test_enrichment_no_params_generated(self):
        """EnrichmentStage does not generate router_p or cascade_t params.
        Param space counts only the 2 routable stages: BinaryStage + AlwaysStage.
        """
        stages = [
            self._make_enrich(),
            _make_binary_stage(),
            _make_always_stage(),
        ]
        ps = build_param_space(stages)
        # 2 routable stages → 1 router_p, 1 cascade_t
        assert set(ps.keys()) == {"router_p0", "cascade_t0"}

    def test_enrichment_with_multiple_enrichments_no_extra_params(self):
        """Multiple EnrichmentStages → still only routable stages count."""
        stages = [
            self._make_enrich("_a"),
            self._make_enrich("_b"),
            _make_always_stage(),
        ]
        ps = build_param_space(stages)
        assert ps == {}  # 1 routable (AlwaysStage) → 0 params

    def test_enrichment_runs_before_routing(self):
        """EnrichmentStage columns are present in working_df when router_fn is called."""
        router_cols: list[list[str]] = []

        def capturing_router(df: pd.DataFrame) -> np.ndarray:
            router_cols.append(list(df.columns))
            return np.full(len(df), 0.5)

        stages = [
            self._make_enrich("_src_lang", "en"),
            _make_always_stage(),
        ]
        op = PhysicalOperator(
            stages=stages,
            router_fn=capturing_router,
        )
        rm = _make_rm(output_df=pd.DataFrame({"input": ["hello"]}))
        op.execute(pd.DataFrame({"input": ["hello"]}), params={}, rm=rm)

        assert len(router_cols) == 1
        assert "_src_lang" in router_cols[0]

    def test_enrichment_columns_available_to_downstream(self):
        """Downstream BinaryStage receives enriched columns from working_df."""
        received_cols: list[list[str]] = []

        def downstream_fn(df: pd.DataFrame) -> pd.DataFrame:
            received_cols.append(list(df.columns))
            return df.assign(output="ok")

        stages = [
            EnrichmentStage(
                role="specialized",
                backend=FnBackend(fn=lambda df: df.assign(_extra="enriched")),
            ),
            BinaryStage(
                role="specialized",
                backend=FnBackend(fn=downstream_fn),
                output_col="output",
            ),
            _make_always_stage(),
        ]
        op = PhysicalOperator(stages=stages)
        rm = _make_rm(output_df=pd.DataFrame({"input": ["hello"]}))
        with patch(
            "cadenza.catalog.physical_operator._score_to_stage",
            return_value=np.array([0]),
        ):
            op.execute(
                pd.DataFrame({"input": ["hello"]}),
                params={"cascade_t0": 0.0},
                rm=rm,
            )

        assert len(received_cols) == 1
        assert "_extra" in received_cols[0]

    def test_enrichment_after_routable_raises(self):
        """EnrichmentStage placed after a routable stage raises ValueError."""
        with pytest.raises(ValueError, match="EnrichmentStage must precede"):
            PhysicalOperator(stages=[
                _make_score_stage(),
                self._make_enrich(),   # ← after routable: invalid
                _make_always_stage(),
            ])

    def test_router_receives_working_df_with_enriched_cols(self):
        """router_fn is called with working_df that includes enriched columns."""
        captured: list[pd.DataFrame] = []

        def capturing_router(df: pd.DataFrame) -> np.ndarray:
            captured.append(df.copy())
            return np.full(len(df), 0.5)

        stages = [
            EnrichmentStage(
                role="specialized",
                backend=FnBackend(fn=lambda df: df.assign(_tag="yes")),
            ),
            _make_always_stage(),
        ]
        op = PhysicalOperator(stages=stages, router_fn=capturing_router)
        rm = _make_rm(output_df=pd.DataFrame({"input": ["hello"]}))
        op.execute(pd.DataFrame({"input": ["hello"]}), params={}, rm=rm)

        assert len(captured) == 1
        assert "_tag" in captured[0].columns
        assert captured[0]["_tag"].iloc[0] == "yes"

    def test_enrichment_with_resource_backend(self):
        """EnrichmentStage works with ResourceBackend (calls rm.get(spec))."""
        enrich_out = pd.DataFrame({"input": ["hello"], "language_code": ["en"]})
        rm = _make_rm(output_df=enrich_out)

        stages = [
            EnrichmentStage(
                role="specialized",
                backend=ResourceBackend(spec="lang_detect_spec"),
                input_col_map={"input": "text"},
                output_col_map={"language_code": "_src_lang"},
            ),
            _make_always_stage(),
        ]
        op = PhysicalOperator(stages=stages)
        result, err = op.execute(
            pd.DataFrame({"input": ["hello"]}), params={}, rm=rm
        )

        assert err is None
        rm.get.assert_any_call("lang_detect_spec")


# ── PhysicalOperator construction validation ──────────────────────────────────

class TestPhysicalOperatorValidation:
    def test_last_stage_must_be_always_stage(self):
        with pytest.raises(ValueError, match="AlwaysStage"):
            PhysicalOperator(stages=[_make_score_stage()])

    def test_empty_stages_raises(self):
        with pytest.raises(ValueError):
            PhysicalOperator(stages=[])

    def test_param_space_auto_built(self):
        op = PhysicalOperator(stages=[_make_score_stage(), _make_always_stage()])
        assert "router_p0" in op.param_space
        assert "cascade_t0" in op.param_space

    def test_flat_map_without_explode_col_raises(self):
        """FLAT_MAP without explode_col raises ValueError."""
        with pytest.raises(ValueError, match="explode_col"):
            PhysicalOperator(
                stages=[_make_binary_stage("_rows"), _make_always_stage()],
                op_type="FLAT_MAP",
                explode_col="",   # missing!
            )


# ── FLAT_MAP explosion ────────────────────────────────────────────────────────

def _make_flat_map_binary(explode_col: str) -> BinaryStage:
    """BinaryStage that stores list-of-dicts in explode_col; None if empty."""
    def _post(raw, result, params):
        rows = []
        for val in raw.get("items", pd.Series(dtype=object)):
            rows.append(val if (val and len(val) > 0) else None)
        result[explode_col] = rows
        return result

    return BinaryStage(
        role="specialized",
        backend=FnBackend(fn=lambda df: df.assign(items=df["input"].apply(
            lambda x: [{"entity_type": "PER", "mention_text": t.strip()}
                       for t in str(x).split(",") if t.strip()] or None
        ))),
        output_col=explode_col,
        post_process_fn=_post,
    )


def _make_flat_map_always(explode_col: str) -> AlwaysStage:
    """AlwaysStage fallback that also stores list-of-dicts."""
    def _post(raw, result, params):
        rows = []
        for val in raw.get("items", pd.Series(dtype=object)):
            rows.append(val if (val and len(val) > 0) else None)
        result[explode_col] = rows
        return result

    return AlwaysStage(
        role="general_purpose",
        backend=FnBackend(fn=lambda df: df.assign(items=df["input"].apply(
            lambda x: [{"entity_type": "GP", "mention_text": t.strip()}
                       for t in str(x).split(",") if t.strip()] or None
        ))),
        post_process_fn=_post,
    )


class TestFlatMap:
    def test_flat_map_explodes_list_column(self):
        """FLAT_MAP: explode_col is expanded into one row per dict element."""
        op = PhysicalOperator(
            stages=[_make_flat_map_always("_rows")],
            op_type="FLAT_MAP",
            explode_col="_rows",
        )
        rm = _make_rm(output_df=pd.DataFrame({"input": ["A, B", "C"]}))
        df = pd.DataFrame({"input": ["A, B", "C"]})
        result, err = op.execute(df, params={}, rm=rm)

        assert err is None
        assert "entity_type" in result.columns
        assert "mention_text" in result.columns
        assert len(result) == 3  # "A, B" → 2 entities, "C" → 1 entity
        assert "_rows" not in result.columns

    def test_flat_map_none_rows_dropped(self):
        """FLAT_MAP: rows with None in explode_col are dropped after explosion."""
        op = PhysicalOperator(
            stages=[_make_flat_map_always("_rows")],
            op_type="FLAT_MAP",
            explode_col="_rows",
        )
        df = pd.DataFrame({"input": ["A, B", ""]})  # "" produces no entities
        rm = _make_rm(output_df=df)
        result, err = op.execute(df, params={}, rm=rm)

        assert err is None
        assert len(result) == 2  # only "A, B" entities remain

    def test_flat_map_cascade_specialized_to_gp(self):
        """FLAT_MAP cascade: rows with quality=0 fall through to AlwaysStage."""
        # Row 0: "A,B" → BinaryStage finds 2 entities (quality 1.0, accepted)
        # Row 1: ""    → BinaryStage finds 0 entities (quality 0.0, cascades to GP)
        #                GP returns ["fallback"] for row 1
        explode_col = "_rows"
        op = PhysicalOperator(
            stages=[
                _make_flat_map_binary(explode_col),
                _make_flat_map_always(explode_col),
            ],
            op_type="FLAT_MAP",
            explode_col=explode_col,
        )
        df = pd.DataFrame({"input": ["A,B", ""]})
        rm = _make_rm(output_df=df)
        result, err = op.execute(df, params={"cascade_t0": 0.5}, rm=rm)

        assert err is None
        # Row 0 ("A,B") → BinaryStage found entities: "A", "B" → quality 1.0 → accepted
        # Row 1 ("")    → BinaryStage None → quality 0.0 → GP; GP also None → dropped
        assert len(result) == 2  # "A", "B" from row 0
