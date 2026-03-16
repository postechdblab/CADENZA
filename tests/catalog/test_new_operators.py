"""
Smoke + unit tests for new M8 operators (text, image, audio).

Tier S — Smoke: operator instantiates, stage count/types are correct.
Tier U — Unit:  prepare/post-process functions produce correct output
                using synthetic DataFrames (no ML models loaded).
"""
from __future__ import annotations

import pandas as pd
import pytest

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    ResourceBackend,
    ScoreStage,
)
from cadenza.catalog.operators.text.op_text_keyphrase import (
    make_op_text_keyphrase,
    _spec_post as _kp_spec_post,
    _gp_prepare as _kp_gp_prepare,
    _gp_post as _kp_gp_post,
)
from cadenza.catalog.operators.text.op_text_sim import (
    make_op_text_sim,
    _spec_post as _sim_spec_post,
    _gp_prepare as _sim_gp_prepare,
    _gp_post as _sim_gp_post,
)
from cadenza.catalog.operators.text.op_text_tox import (
    make_op_text_tox,
    _spec_post as _tox_spec_post,
    _gp_prepare as _tox_gp_prepare,
    _gp_post as _tox_gp_post,
)
from cadenza.catalog.operators.text.op_text_lang import (
    make_op_text_lang,
    _spec_post as _lang_spec_post,
    _gp_prepare as _lang_gp_prepare,
    _gp_post as _lang_gp_post,
)
from cadenza.catalog.operators.image.op_image_depth import make_op_image_depth
from cadenza.catalog.operators.image.op_image_face import (
    make_op_image_face,
    _spec_post as _face_spec_post,
    _gp_prepare as _face_gp_prepare,
    _gp_post as _face_gp_post,
)
from cadenza.catalog.operators.image.op_image_sim import make_op_image_sim
from cadenza.catalog.operators.audio.op_audio_asr import (
    make_op_audio_asr,
    _asr_prepare,
    _asr_post,
)
from cadenza.catalog.operators.audio.op_audio_cls import make_op_audio_cls
from cadenza.catalog.operators.audio.op_audio_senti import make_op_audio_senti


# ===========================================================================
# TIER S — Smoke Tests
# ===========================================================================

class TestSmokeText:

    @pytest.mark.parametrize("factory,op_type,n_stages,stage0_cls,stage1_cls", [
        (make_op_text_keyphrase, "FLAT_MAP", 2, BinaryStage,  AlwaysStage),
        (make_op_text_sim,       "MAP",      2, ScoreStage,   AlwaysStage),
        (make_op_text_tox,       "MAP",      2, BinaryStage,  AlwaysStage),
        (make_op_text_lang,      "MAP",      2, ScoreStage,   AlwaysStage),
    ])
    def test_s01_instantiation(self, factory, op_type, n_stages, stage0_cls, stage1_cls):
        op = factory()
        assert op.op_type == op_type
        assert len(op.stages) == n_stages
        assert isinstance(op.stages[0], stage0_cls)
        assert isinstance(op.stages[1], stage1_cls)

    @pytest.mark.parametrize("factory", [
        make_op_text_sim, make_op_text_tox, make_op_text_lang,
        make_op_text_keyphrase,
    ])
    def test_s02_param_space(self, factory):
        op = factory()
        ps = op.param_space
        assert "router_p0" in ps
        assert "cascade_t0" in ps

    def test_s03_keyphrase_is_flat_map_with_explode_col(self):
        op = make_op_text_keyphrase()
        assert op.op_type == "FLAT_MAP"
        assert op.explode_col == "_keyphrase_rows"

    def test_s04_text_backends_are_resource_backed(self):
        for factory in (make_op_text_keyphrase, make_op_text_sim,
                        make_op_text_tox, make_op_text_lang):
            op = factory()
            assert isinstance(op.stages[0].backend, ResourceBackend)
            assert isinstance(op.stages[1].backend, ResourceBackend)


class TestSmokeImage:

    @pytest.mark.parametrize("factory,op_type,n_stages,stage0_cls", [
        (make_op_image_depth, "MAP", 1, AlwaysStage),
        (make_op_image_face,  "MAP", 2, BinaryStage),
        (make_op_image_sim,   "MAP", 1, AlwaysStage),
    ])
    def test_s01_instantiation(self, factory, op_type, n_stages, stage0_cls):
        op = factory()
        assert op.op_type == op_type
        assert len(op.stages) == n_stages
        assert isinstance(op.stages[0], stage0_cls)

    def test_s02_face_has_gp_stage(self):
        op = make_op_image_face()
        assert isinstance(op.stages[1], AlwaysStage)
        assert op.stages[1].role == "general_purpose"

    def test_s03_depth_single_stage_no_param_space(self):
        op = make_op_image_depth()
        # Single AlwaysStage → no router/cascade params
        assert "router_p0" not in op.param_space
        assert "cascade_t0" not in op.param_space

    def test_s04_map_ops_no_explode_col(self):
        for factory in (make_op_image_depth, make_op_image_face, make_op_image_sim):
            op = factory()
            assert not op.explode_col


class TestSmokeAudio:

    @pytest.mark.parametrize("factory,op_type,n_stages,stage0_cls", [
        (make_op_audio_asr,   "FLAT_MAP", 1, AlwaysStage),
        (make_op_audio_cls,   "MAP",      1, AlwaysStage),
        (make_op_audio_senti, "MAP",      1, AlwaysStage),
    ])
    def test_s01_instantiation(self, factory, op_type, n_stages, stage0_cls):
        op = factory()
        assert op.op_type == op_type
        assert len(op.stages) == n_stages
        assert isinstance(op.stages[0], stage0_cls)

    def test_s02_asr_has_explode_col(self):
        op = make_op_audio_asr()
        assert op.explode_col == "_asr_rows"

    def test_s03_map_audio_no_explode_col(self):
        for factory in (make_op_audio_cls, make_op_audio_senti):
            op = factory()
            assert not op.explode_col

    def test_s04_audio_backends_resource_backed(self):
        for factory in (make_op_audio_asr, make_op_audio_cls, make_op_audio_senti):
            op = factory()
            assert isinstance(op.stages[0].backend, ResourceBackend)


# ===========================================================================
# TIER U — Unit Tests (no ML models)
# ===========================================================================

class TestTextKeyphraseUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_spec_post_basic(self):
        raw = pd.DataFrame({
            "keyphrases": [["machine learning", "neural networks"]],
            "scores": [[0.9, 0.8]],
        })
        result = self._empty_result()
        out = _kp_spec_post(raw, result, {})
        rows = out["_keyphrase_rows"].iloc[0]
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert rows[0]["keyphrase"] == "machine learning"
        assert rows[0]["score"] == pytest.approx(0.9)

    def test_spec_post_empty_keyphrases(self):
        raw = pd.DataFrame({"keyphrases": [[]], "scores": [[]]})
        result = self._empty_result()
        out = _kp_spec_post(raw, result, {})
        assert out["_keyphrase_rows"].iloc[0] is None

    def test_gp_prepare_builds_prompt(self):
        df = pd.DataFrame({"input": ["Deep learning is powerful."]})
        out = _kp_gp_prepare(df, {})
        assert "prompt" in out.columns
        assert "system_message" in out.columns
        assert "keyphrase" in out["prompt"].iloc[0]

    def test_gp_post_parses_json(self):
        raw = pd.DataFrame({"response": ['[{"keyphrase": "deep learning", "score": 0.95}]']})
        result = self._empty_result()
        out = _kp_gp_post(raw, result, {})
        rows = out["_keyphrase_rows"].iloc[0]
        assert rows is not None
        assert rows[0]["keyphrase"] == "deep learning"
        assert rows[0]["score"] == pytest.approx(0.95)

    def test_gp_post_empty_array(self):
        raw = pd.DataFrame({"response": ["[]"]})
        result = self._empty_result()
        out = _kp_gp_post(raw, result, {})
        assert out["_keyphrase_rows"].iloc[0] is None

    def test_gp_post_invalid_json(self):
        raw = pd.DataFrame({"response": ["not json"]})
        result = self._empty_result()
        out = _kp_gp_post(raw, result, {})
        assert out["_keyphrase_rows"].iloc[0] is None


class TestTextSimUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_spec_post_maps_similarity_score(self):
        raw = pd.DataFrame({"similarity_score": [0.85]})
        result = self._empty_result()
        out = _sim_spec_post(raw, result, {})
        assert out["score"].iloc[0] == pytest.approx(0.85)

    def test_spec_post_clips_to_0_1(self):
        raw = pd.DataFrame({"similarity_score": [-0.1, 1.5]})
        result = self._empty_result(2)
        out = _sim_spec_post(raw, result, {})
        assert out["score"].iloc[0] == pytest.approx(0.0)
        assert out["score"].iloc[1] == pytest.approx(1.0)

    def test_gp_prepare_includes_both_texts(self):
        df = pd.DataFrame({"left": ["Hello world"], "right": ["Hi there"]})
        out = _sim_gp_prepare(df, {})
        assert "Hello world" in out["prompt"].iloc[0]
        assert "Hi there" in out["prompt"].iloc[0]

    def test_gp_post_parses_score(self):
        raw = pd.DataFrame({"response": ['{"score": 0.73}']})
        result = self._empty_result()
        out = _sim_gp_post(raw, result, {})
        assert out["score"].iloc[0] == pytest.approx(0.73)

    def test_gp_post_fallback_on_invalid(self):
        raw = pd.DataFrame({"response": ["sorry, can't help"]})
        result = self._empty_result()
        out = _sim_gp_post(raw, result, {})
        assert 0.0 <= out["score"].iloc[0] <= 1.0


class TestTextToxUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_spec_post_toxic(self):
        raw = pd.DataFrame({
            "is_toxic": [True],
            "top_label": ["insult"],
            "scores": [{"insult": 0.92, "toxic": 0.1}],
        })
        result = self._empty_result()
        out = _tox_spec_post(raw, result, {})
        assert out["is_toxic"].iloc[0] == True
        assert out["top_label"].iloc[0] == "INSULT"
        assert out["score"].iloc[0] == pytest.approx(0.92)

    def test_spec_post_non_toxic(self):
        raw = pd.DataFrame({
            "is_toxic": [False],
            "top_label": ["non-toxic"],
            "scores": [{"non-toxic": 0.95}],
        })
        result = self._empty_result()
        out = _tox_spec_post(raw, result, {})
        assert out["is_toxic"].iloc[0] == False
        assert out["top_label"].iloc[0] == "NON_TOXIC"

    def test_gp_prepare_mentions_categories(self):
        df = pd.DataFrame({"input": ["You're terrible!"]})
        out = _tox_gp_prepare(df, {})
        assert "is_toxic" in out["prompt"].iloc[0]
        assert "insult" in out["prompt"].iloc[0]

    def test_gp_post_parses_toxic_response(self):
        raw = pd.DataFrame({"response": ['{"is_toxic": true, "top_label": "THREAT", "score": 0.88}']})
        result = self._empty_result()
        out = _tox_gp_post(raw, result, {})
        assert out["is_toxic"].iloc[0] == True
        assert out["top_label"].iloc[0] == "THREAT"
        assert out["score"].iloc[0] == pytest.approx(0.88)

    def test_gp_post_defaults_on_invalid(self):
        raw = pd.DataFrame({"response": ["cannot determine"]})
        result = self._empty_result()
        out = _tox_gp_post(raw, result, {})
        assert out["is_toxic"].iloc[0] == False
        assert out["top_label"].iloc[0] == "NON_TOXIC"


class TestTextLangUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_spec_post_maps_language(self):
        raw = pd.DataFrame({"language": ["fr"], "score": [0.99]})
        result = self._empty_result()
        out = _lang_spec_post(raw, result, {})
        assert out["language_code"].iloc[0] == "fr"
        assert out["score"].iloc[0] == pytest.approx(0.99)

    def test_spec_post_fills_null_language(self):
        raw = pd.DataFrame({"language": [None], "score": [None]})
        result = self._empty_result()
        out = _lang_spec_post(raw, result, {})
        assert out["language_code"].iloc[0] == "und"
        assert out["score"].iloc[0] == pytest.approx(0.5)

    def test_gp_prepare_prompt(self):
        df = pd.DataFrame({"input": ["Bonjour le monde"]})
        out = _lang_gp_prepare(df, {})
        assert "language_code" in out["prompt"].iloc[0]
        assert "Bonjour" in out["prompt"].iloc[0]

    def test_gp_post_parses_language(self):
        raw = pd.DataFrame({"response": ['{"language_code": "de", "score": 0.97}']})
        result = self._empty_result()
        out = _lang_gp_post(raw, result, {})
        assert out["language_code"].iloc[0] == "de"
        assert out["score"].iloc[0] == pytest.approx(0.97)

    def test_gp_post_default_on_invalid(self):
        raw = pd.DataFrame({"response": ["no idea"]})
        result = self._empty_result()
        out = _lang_gp_post(raw, result, {})
        assert out["language_code"].iloc[0] == "und"


class TestImageFaceUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_spec_post_maps_emotion(self):
        raw = pd.DataFrame({"emotion": ["Happy"], "score": [0.93]})
        result = self._empty_result()
        out = _face_spec_post(raw, result, {})
        assert out["emotion"].iloc[0] == "happy"
        assert out["score"].iloc[0] == pytest.approx(0.93)

    def test_spec_post_null_emotion_defaults(self):
        raw = pd.DataFrame({"emotion": [None], "score": [None]})
        result = self._empty_result()
        out = _face_spec_post(raw, result, {})
        assert out["emotion"].iloc[0] == "neutral"
        assert out["score"].iloc[0] == pytest.approx(0.5)

    def test_gp_prepare_includes_valid_labels(self):
        df = pd.DataFrame({"input": ["img_placeholder"]})
        out = _face_gp_prepare(df, {})
        prompt = out["prompt"].iloc[0]
        assert "happy" in prompt
        assert "angry" in prompt
        assert "emotion" in prompt

    def test_gp_post_parses_emotion(self):
        raw = pd.DataFrame({"response": ['{"emotion": "sad", "score": 0.78}']})
        result = self._empty_result()
        out = _face_gp_post(raw, result, {})
        assert out["emotion"].iloc[0] == "sad"
        assert out["score"].iloc[0] == pytest.approx(0.78)

    def test_gp_post_invalid_label_defaults_neutral(self):
        raw = pd.DataFrame({"response": ['{"emotion": "confused", "score": 0.5}']})
        result = self._empty_result()
        out = _face_gp_post(raw, result, {})
        assert out["emotion"].iloc[0] == "neutral"


class TestAudioASRUnit:

    def _empty_result(self, n=1):
        return pd.DataFrame(index=range(n))

    def test_asr_post_with_chunks(self):
        raw = pd.DataFrame({
            "text": ["Hello world"],
            "chunks": [[
                {"timestamp": [0.0, 1.5], "text": "Hello"},
                {"timestamp": [1.5, 3.0], "text": "world"},
            ]],
        })
        result = self._empty_result()
        out = _asr_post(raw, result, {})
        rows = out["_asr_rows"].iloc[0]
        assert isinstance(rows, list)
        assert len(rows) == 2
        assert rows[0]["seg_idx"] == 0
        assert rows[0]["start_sec"] == pytest.approx(0.0)
        assert rows[0]["end_sec"] == pytest.approx(1.5)
        assert rows[0]["text"] == "Hello"
        assert rows[1]["seg_idx"] == 1

    def test_asr_post_no_chunks_emits_single_row(self):
        raw = pd.DataFrame({"text": ["Full transcript text"], "chunks": [[]]})
        result = self._empty_result()
        out = _asr_post(raw, result, {})
        rows = out["_asr_rows"].iloc[0]
        assert isinstance(rows, list)
        assert len(rows) == 1
        assert rows[0]["text"] == "Full transcript text"
        assert rows[0]["seg_idx"] == 0

    def test_asr_post_empty_text_returns_none(self):
        raw = pd.DataFrame({"text": [""], "chunks": [[]]})
        result = self._empty_result()
        out = _asr_post(raw, result, {})
        assert out["_asr_rows"].iloc[0] is None

    def test_asr_prepare_auto_sets_none_language(self):
        df = pd.DataFrame({"audio": ["audio.wav"]})
        out = _asr_prepare(df, {"lang": "auto"})
        assert out["language"].iloc[0] is None

    def test_asr_prepare_explicit_lang(self):
        df = pd.DataFrame({"audio": ["audio.wav"]})
        out = _asr_prepare(df, {"lang": "ko"})
        assert out["language"].iloc[0] == "ko"

    def test_asr_post_none_timestamp_values(self):
        raw = pd.DataFrame({
            "text": ["test"],
            "chunks": [[{"timestamp": [None, None], "text": "test"}]],
        })
        result = self._empty_result()
        out = _asr_post(raw, result, {})
        rows = out["_asr_rows"].iloc[0]
        assert rows[0]["start_sec"] == pytest.approx(0.0)
        assert rows[0]["end_sec"] == pytest.approx(0.0)
