"""
Smoke + unit tests for image operators (cadenza-new/catalog/operators/image/).

Tier S — Smoke: operator instantiates, stage count/types are correct, param_space exists.
Tier U — Unit:  prepare_input_fn and post_process_fn produce correct output
                using synthetic DataFrames (no ML models loaded).
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    EnrichmentStage,
    FnBackend,
    ResourceBackend,
    ScoreStage,
)

# ── imports ───────────────────────────────────────────────────────────────────

from cadenza.catalog.operators.image.op_image_cap import make_op_image_cap
from cadenza.catalog.operators.image.op_image_cls import make_op_image_cls
from cadenza.catalog.operators.image.op_image_edit import make_op_image_edit, _apply_pil_edit
from cadenza.catalog.operators.image.op_image_embed import make_op_image_embed
from cadenza.catalog.operators.image.op_image_keypt import make_op_image_keypt
from cadenza.catalog.operators.image.op_image_obj import make_op_image_obj
from cadenza.catalog.operators.image.op_image_ocr import make_op_image_ocr
from cadenza.catalog.operators.image.op_image_pair_score import make_op_image_pair_score
from cadenza.catalog.operators.image.op_image_region import make_op_image_region
from cadenza.catalog.operators.image.op_image_scene_rel import make_op_image_scene_rel
from cadenza.catalog.operators.image.op_image_vqa import make_op_image_vqa


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_pil(w=64, h=64, colour=(100, 150, 200)):
    """Return a tiny solid-colour PIL Image for testing."""
    from PIL import Image
    return Image.new("RGB", (w, h), colour)


# ===========================================================================
# TIER S — Smoke Tests
# ===========================================================================

class TestSmoke:
    """Verify factory functions return correctly-structured PhysicalOperators."""

    @pytest.mark.parametrize("factory,op_type,stage0_cls,stage1_cls", [
        (make_op_image_cap,        "MAP",      BinaryStage, AlwaysStage),
        (make_op_image_vqa,        "MAP",      BinaryStage, AlwaysStage),
        (make_op_image_cls,        "MAP",      ScoreStage,  AlwaysStage),
        (make_op_image_embed,      "MAP",      BinaryStage, AlwaysStage),
        (make_op_image_obj,        "FLAT_MAP", ScoreStage,  AlwaysStage),
        (make_op_image_region,     "FLAT_MAP", BinaryStage, AlwaysStage),
        (make_op_image_ocr,        "MAP",      BinaryStage, AlwaysStage),
        (make_op_image_keypt,      "MAP",      ScoreStage,  AlwaysStage),
        (make_op_image_scene_rel,  "FLAT_MAP", EnrichmentStage, AlwaysStage),
        (make_op_image_pair_score, "MAP",      ScoreStage,  AlwaysStage),
        (make_op_image_edit,       "MAP",      BinaryStage, AlwaysStage),
    ])
    def test_s01_instantiation(self, factory, op_type, stage0_cls, stage1_cls):
        op = factory()
        assert op.op_type == op_type
        assert len(op.stages) == 2
        assert isinstance(op.stages[0], stage0_cls)
        assert isinstance(op.stages[1], stage1_cls)

    @pytest.mark.parametrize("factory", [
        make_op_image_cap, make_op_image_vqa, make_op_image_cls,
        make_op_image_embed, make_op_image_obj, make_op_image_region,
        make_op_image_ocr, make_op_image_keypt,
        make_op_image_pair_score, make_op_image_edit,
        # make_op_image_scene_rel excluded: EnrichmentStage+AlwaysStage → empty param_space
    ])
    def test_s02_param_space_has_router_and_cascade(self, factory):
        op = factory()
        ps = op.param_space
        # 2-stage operators: one router logit + one cascade threshold
        assert "router_p0" in ps, f"param_space missing router_p0: {list(ps)}"
        assert "cascade_t0" in ps, f"param_space missing cascade_t0: {list(ps)}"

    @pytest.mark.parametrize("factory,expected_spec_role", [
        (make_op_image_cap,        "specialized"),
        (make_op_image_vqa,        "specialized"),
        (make_op_image_cls,        "specialized"),
        (make_op_image_embed,      "specialized"),
        (make_op_image_obj,        "specialized"),
        (make_op_image_region,     "specialized"),
        (make_op_image_ocr,        "specialized"),
        (make_op_image_keypt,      "specialized"),
        (make_op_image_scene_rel,  "specialized"),
        (make_op_image_pair_score, "specialized"),
        (make_op_image_edit,       "specialized"),
    ])
    def test_s03_stage_roles(self, factory, expected_spec_role):
        op = factory()
        assert op.stages[0].role == expected_spec_role
        assert op.stages[1].role == "general_purpose"

    def test_s04_flat_map_ops_have_explode_col(self):
        for factory in (make_op_image_obj, make_op_image_region, make_op_image_scene_rel):
            op = factory()
            assert op.explode_col is not None, f"{factory.__name__} FLAT_MAP must have explode_col"
            assert isinstance(op.explode_col, str)

    def test_s05_map_ops_have_no_explode_col(self):
        for factory in (make_op_image_cap, make_op_image_vqa, make_op_image_cls,
                        make_op_image_embed, make_op_image_ocr, make_op_image_keypt,
                        make_op_image_pair_score, make_op_image_edit):
            op = factory()
            assert not op.explode_col, f"{factory.__name__} MAP must have empty explode_col, got {op.explode_col!r}"

    def test_s06_op_image_edit_gp_uses_fnbackend(self):
        op = make_op_image_edit()
        assert isinstance(op.stages[1].backend, FnBackend)

    def test_s07_specialized_backends_are_resource_backed(self):
        for factory in (make_op_image_cap, make_op_image_vqa, make_op_image_cls,
                        make_op_image_obj, make_op_image_region, make_op_image_ocr,
                        make_op_image_keypt, make_op_image_scene_rel,  # EnrichmentStage also has ResourceBackend
                        make_op_image_pair_score):
            op = factory()
            assert isinstance(op.stages[0].backend, ResourceBackend), (
                f"{factory.__name__} specialized stage must use ResourceBackend"
            )


# ===========================================================================
# TIER U — Unit Tests (no ML models)
# ===========================================================================

class TestImageEmbedUnit:
    def test_gp_prepare_creates_text_col(self):
        from cadenza.catalog.operators.image.op_image_embed import _gp_prepare
        img = _make_pil(64, 48, (200, 100, 50))
        df = pd.DataFrame({"input": [img, img]})
        out = _gp_prepare(df)
        assert "text" in out.columns
        assert all(isinstance(t, str) for t in out["text"])

    def test_gp_prepare_non_pil_fallback(self):
        from cadenza.catalog.operators.image.op_image_embed import _gp_prepare
        df = pd.DataFrame({"input": ["not_an_image"]})
        out = _gp_prepare(df)
        assert out["text"].iloc[0] == "image"

    def test_gp_prepare_contains_size(self):
        from cadenza.catalog.operators.image.op_image_embed import _gp_prepare
        img = _make_pil(64, 48, (200, 100, 50))
        df = pd.DataFrame({"input": [img]})
        out = _gp_prepare(df)
        assert "64x48" in out["text"].iloc[0]


class TestImageClsUnit:
    def test_spec_prepare_injects_candidate_labels(self):
        from cadenza.catalog.operators.image.op_image_cls import _spec_prepare
        img = _make_pil()
        df = pd.DataFrame({"image": [img]})
        df["labels"] = [['cat', 'dog']] * len(df)

        out = _spec_prepare(df)
        assert "candidate_labels" in out.columns
        assert out["candidate_labels"].iloc[0] == ["cat", "dog"]

    def test_spec_post_extracts_top_label(self):
        from cadenza.catalog.operators.image.op_image_cls import _spec_post

        class _Pred:
            def __init__(self, label, score):
                self.label, self.score = label, score

        raw = pd.DataFrame({"predictions": [[_Pred("cat", 0.9), _Pred("dog", 0.1)]]})
        result = pd.DataFrame({"image": [None]})
        result["labels"] = [['cat', 'dog']] * len(result)

        out = _spec_post(raw, result)
        assert out["label"].iloc[0] == "CAT"
        assert abs(out["score"].iloc[0] - 0.9) < 1e-6

    def test_gp_post_parses_json(self):
        from cadenza.catalog.operators.image.op_image_cls import _gp_post
        raw = pd.DataFrame({"response": ['{"label": "cat", "score": 0.85}']})
        result = pd.DataFrame({"image": [None]})
        result["labels"] = [['cat', 'dog']] * len(result)

        out = _gp_post(raw, result)
        assert out["label"].iloc[0] == "CAT"
        assert abs(out["score"].iloc[0] - 0.85) < 1e-6


class TestImageObjUnit:
    def _make_yolo_obj(self, label, score, x1, y1, x2, y2):
        return {
            "label": label, "score": score,
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }

    def test_spec_post_filters_by_min_score(self):
        from cadenza.catalog.operators.image.op_image_obj import _spec_post
        objs = [
            self._make_yolo_obj("cat", 0.8, 10, 10, 50, 50),
            self._make_yolo_obj("dog", 0.2, 20, 20, 60, 60),  # below threshold
        ]
        raw = pd.DataFrame({"objects": [objs]})
        result = pd.DataFrame({"input": [None]})
        result["min_score"] = [0.5] * len(result)

        result["max_objects"] = [20] * len(result)

        out = _spec_post(raw, result)
        rows = out["_obj_rows"].iloc[0]
        assert len(rows) == 1
        assert rows[0]["label"] == "CAT"

    def test_spec_post_empty_list_yields_none(self):
        from cadenza.catalog.operators.image.op_image_obj import _spec_post
        raw = pd.DataFrame({"objects": [[]]})
        result = pd.DataFrame({"input": [None]})
        result["min_score"] = [0.3] * len(result)

        result["max_objects"] = [20] * len(result)

        out = _spec_post(raw, result)
        assert out["_obj_rows"].iloc[0] is None
        assert out["_avg_score"].iloc[0] == 0.0

    def test_gp_post_parses_json_array(self):
        from cadenza.catalog.operators.image.op_image_obj import _gp_post
        resp = json.dumps([{
            "label": "person", "score": 0.9,
            "bbox": {"x1": 0.1, "y1": 0.1, "x2": 0.5, "y2": 0.9},
        }])
        raw = pd.DataFrame({"response": [resp]})
        result = pd.DataFrame({"input": [None]})
        result["min_score"] = [0.3] * len(result)

        result["max_objects"] = [20] * len(result)

        out = _gp_post(raw, result)
        rows = out["_obj_rows"].iloc[0]
        assert rows[0]["label"] == "PERSON"


class TestImageRegionUnit:
    def _make_seg(self, label, label_id, pixel_ratio):
        return {"label": label, "label_id": label_id, "pixel_ratio": pixel_ratio}

    def test_spec_post_filters_by_min_ratio(self):
        from cadenza.catalog.operators.image.op_image_region import _spec_post
        segs = [self._make_seg("sky", 2, 0.5), self._make_seg("person", 12, 0.005)]
        raw = pd.DataFrame({"segments": [segs]})
        result = pd.DataFrame({"input": [None]})
        result["min_pixel_ratio"] = [0.01] * len(result)

        out = _spec_post(raw, result)
        rows = out["_region_rows"].iloc[0]
        assert len(rows) == 1
        assert rows[0]["label"] == "sky"

    def test_gp_post_parses_json(self):
        from cadenza.catalog.operators.image.op_image_region import _gp_post
        resp = json.dumps([{"label": "sky", "pixel_ratio": 0.4}])
        raw = pd.DataFrame({"response": [resp]})
        result = pd.DataFrame({"input": [None]})
        result["min_pixel_ratio"] = [0.01] * len(result)

        out = _gp_post(raw, result)
        assert out["_region_rows"].iloc[0][0]["label"] == "sky"


class TestImageSceneRelUnit:
    def test_enrich_post_saves_caption(self):
        from cadenza.catalog.operators.image.op_image_scene_rel import _enrich_post
        raw = pd.DataFrame({"caption": ["A dog sits on a mat."]})
        result = pd.DataFrame({"input": [None]})
        out = _enrich_post(raw, result)
        assert "_caption" in out.columns
        assert out["_caption"].iloc[0] == "A dog sits on a mat."

    def test_enrich_post_empty_caption_fallback(self):
        from cadenza.catalog.operators.image.op_image_scene_rel import _enrich_post
        raw = pd.DataFrame({"caption": [None]})
        result = pd.DataFrame({"input": [None]})
        out = _enrich_post(raw, result)
        assert out["_caption"].iloc[0] == ""

    def test_gp_prepare_includes_caption_hint(self):
        from cadenza.catalog.operators.image.op_image_scene_rel import _gp_prepare
        df = pd.DataFrame({"input": [None], "_caption": ["A cat on a table."]})
        df["max_relations"] = [5] * len(df)

        df["min_score"] = [0.3] * len(df)

        out = _gp_prepare(df)
        assert "A cat on a table." in out["prompt"].iloc[0]

    def test_gp_post_parses_json(self):
        from cadenza.catalog.operators.image.op_image_scene_rel import _gp_post
        resp = json.dumps([{"subject": "dog", "predicate": "SITTING_ON", "object": "mat", "score": 0.8}])
        raw = pd.DataFrame({"response": [resp]})
        result = pd.DataFrame({"input": [None]})
        result["max_relations"] = [10] * len(result)

        result["min_score"] = [0.3] * len(result)

        out = _gp_post(raw, result)
        rows = out["_rel_rows"].iloc[0]
        assert rows[0]["predicate"] == "SITTING_ON"


class TestImagePairScoreUnit:
    def test_spec_prepare_wraps_right_as_list(self):
        from cadenza.catalog.operators.image.op_image_pair_score import _spec_prepare
        df = pd.DataFrame({"image": [None], "right": ["a cat"]})
        out = _spec_prepare(df)
        assert out["candidate_labels"].iloc[0] == ["a cat"]

    def test_spec_post_extracts_score(self):
        from cadenza.catalog.operators.image.op_image_pair_score import _spec_post

        class _Pred:
            def __init__(self, score):
                self.score = score

        raw = pd.DataFrame({"predictions": [[_Pred(0.75)]]})
        result = pd.DataFrame({"image": [None]})
        out = _spec_post(raw, result)
        assert abs(out["score"].iloc[0] - 0.75) < 1e-6

    def test_gp_post_parses_score(self):
        from cadenza.catalog.operators.image.op_image_pair_score import _gp_post
        raw = pd.DataFrame({"response": ['{"score": 0.6}']})
        result = pd.DataFrame({"image": [None]})
        out = _gp_post(raw, result)
        assert abs(out["score"].iloc[0] - 0.6) < 1e-6


class TestImageEditUnit:
    def test_apply_pil_grayscale(self):
        img = _make_pil(32, 32, (200, 100, 50))
        edited = _apply_pil_edit(img, "grayscale")
        from PIL import Image
        assert isinstance(edited, Image.Image)
        # Grayscale converted back to RGB — all channels should be equal
        arr = list(edited.getdata())
        assert all(px[0] == px[1] == px[2] for px in arr[:10])

    def test_apply_pil_rotate(self):
        img = _make_pil(40, 20)
        edited = _apply_pil_edit(img, "rotate 90")
        assert edited.size == (20, 40)  # expand=True swaps dimensions

    def test_apply_pil_no_match_returns_copy(self):
        img = _make_pil(32, 32)
        edited = _apply_pil_edit(img, "unknown instruction xyz")
        assert edited.size == img.size

    def test_spec_post_renames_column(self):
        from cadenza.catalog.operators.image.op_image_edit import _spec_post
        img = _make_pil()
        raw = pd.DataFrame({"edited_image": [img]})
        result = pd.DataFrame({"input": [None]})
        out = _spec_post(raw, result)
        assert "image" in out.columns


class TestImageCapUnit:
    def test_gp_post_extracts_caption(self):
        from cadenza.catalog.operators.image.op_image_cap import _gp_post
        raw = pd.DataFrame({"response": ["A red sunset over the ocean."]})
        result = pd.DataFrame({"input": [None]})
        out = _gp_post(raw, result)
        assert out["caption"].iloc[0] == "A red sunset over the ocean."

    def test_gp_post_empty_uses_fallback(self):
        from cadenza.catalog.operators.image.op_image_cap import _gp_post
        raw = pd.DataFrame({"response": [""]})
        result = pd.DataFrame({"input": [None]})
        out = _gp_post(raw, result)
        assert out["caption"].iloc[0] == "An image."


class TestImageVQAUnit:
    def test_spec_prepare_injects_question(self):
        from cadenza.catalog.operators.image.op_image_vqa import _spec_prepare
        df = pd.DataFrame({"image": [None]})
        df["question"] = ['How many dogs?'] * len(df)

        out = _spec_prepare(df)
        assert out["question"].iloc[0] == "How many dogs?"

    def test_gp_post_extracts_answer(self):
        from cadenza.catalog.operators.image.op_image_vqa import _gp_post
        raw = pd.DataFrame({"response": ["Three dogs."]})
        result = pd.DataFrame({"input": [None]})
        out = _gp_post(raw, result)
        assert out["answer"].iloc[0] == "Three dogs."


class TestImageOCRUnit:
    def test_gp_prepare_uses_mode_hint(self):
        from cadenza.catalog.operators.image.op_image_ocr import _gp_prepare
        df = pd.DataFrame({"image": [None]})
        df["mode"] = ['handwritten'] * len(df)

        out = _gp_prepare(df)
        assert "handwritten" in out["prompt"].iloc[0]

    def test_gp_post_returns_text(self):
        from cadenza.catalog.operators.image.op_image_ocr import _gp_post
        raw = pd.DataFrame({"response": ["Hello World\nSecond line"]})
        result = pd.DataFrame({"input": [None]})
        out = _gp_post(raw, result)
        assert "Hello World" in out["text"].iloc[0]


class TestImageKeyptUnit:
    def _make_yolo_obj(self, label, score, x1=0, y1=0, x2=100, y2=100):
        return {"label": label, "score": score,
                "box": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}}

    def test_spec_post_pose_keypoints(self):
        from cadenza.catalog.operators.image.op_image_keypt import _spec_post
        # Simulate Pose model output: one person, two keypoints (normalised coords)
        person_kpts = [
            {"kpt_idx": 0, "label": "nose", "x": 0.5, "y": 0.1, "score": 0.95},
            {"kpt_idx": 1, "label": "left_eye", "x": 0.45, "y": 0.08, "score": 0.92},
        ]
        objs = [self._make_yolo_obj("person", 0.9, 10, 10, 50, 90)]
        raw = pd.DataFrame({"objects": [objs], "keypoints": [[person_kpts]]})
        result = pd.DataFrame({"input": [None]})
        result["max_points"] = [5] * len(result)

        out = _spec_post(raw, result)
        kpts = out["keypoints"].iloc[0]
        assert len(kpts) == 2
        assert kpts[0]["label"] == "nose"
        assert abs(kpts[0]["x"] - 0.5) < 1e-6
        assert abs(kpts[0]["y"] - 0.1) < 1e-6

    def test_spec_post_no_keypoints_returns_empty(self):
        from cadenza.catalog.operators.image.op_image_keypt import _spec_post
        raw = pd.DataFrame({"objects": [None], "keypoints": [None]})
        result = pd.DataFrame({"input": [None]})
        result["max_points"] = [5] * len(result)

        out = _spec_post(raw, result)
        assert out["keypoints"].iloc[0] == []
        assert out["_kpt_score"].iloc[0] == 0.0

    def test_gp_post_parses_json(self):
        from cadenza.catalog.operators.image.op_image_keypt import _gp_post
        resp = json.dumps([{"kpt_idx": 0, "x": 0.5, "y": 0.5, "label": "center", "score": 0.9}])
        raw = pd.DataFrame({"response": [resp]})
        result = pd.DataFrame({"input": [None]})
        result["max_points"] = [5] * len(result)

        out = _gp_post(raw, result)
        assert out["keypoints"].iloc[0][0]["label"] == "center"
