"""
OpImageKeypt — Image Keypoint Detection operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    max_points (int, default=17) — maximum keypoints to return
Outputs:   [keypoints (list of dicts), score (float)]
op_type:   MAP

keypoints format: [{"kpt_idx": int, "x": float, "y": float, "label": str, "score": float}, ...]
  Coordinates are normalised to [0, 1] relative to image size.

Stages:
  ScoreStage   (specialized)    : ObjectDetection.Pose.nano — YOLO-Pose 17 COCO human keypoints
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM JSON
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.catalog.operators._parse import parse_json_array
from cadenza.resource.tasks import ObjectDetection, VisionLanguage

_SCORE_COL = "_kpt_score"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract YOLO-Pose keypoints from the primary (highest-confidence) person."""
    params = result.attrs.get("_params", {})
    max_points = int(params.get("max_points", 17))
    all_keypoints, all_scores = [], []

    kpt_series = raw.get("keypoints", pd.Series(dtype=object))
    obj_series = raw.get("objects", pd.Series(dtype=object))

    for person_kpts, objects in zip(kpt_series, obj_series):
        # person_kpts: list-of-lists — one list per detected person
        if not isinstance(person_kpts, list) or not person_kpts:
            all_keypoints.append([])
            all_scores.append(0.0)
            continue

        # Pick the person with the highest bounding-box confidence
        if isinstance(objects, list) and len(objects) == len(person_kpts):
            best_idx = 0
            best_sc = -1.0
            for i, obj in enumerate(objects):
                if hasattr(obj, "__dict__"):
                    obj = vars(obj)
                sc = float(obj.get("score", 0.0)) if isinstance(obj, dict) else 0.0
                if sc > best_sc:
                    best_sc, best_idx = sc, i
        else:
            best_idx = 0

        kpts = person_kpts[best_idx][:max_points]
        cleaned = []
        for k in kpts:
            if hasattr(k, "__dict__"):
                k = vars(k)
            if not isinstance(k, dict):
                continue
            cleaned.append({
                "kpt_idx": int(k.get("kpt_idx", len(cleaned))),
                "label": str(k.get("label", "")),
                "x": float(k.get("x", 0.0)),
                "y": float(k.get("y", 0.0)),
                "score": float(k.get("score", 0.0)),
            })

        avg_score = sum(k["score"] for k in cleaned) / len(cleaned) if cleaned else 0.0
        all_keypoints.append(cleaned)
        all_scores.append(avg_score)

    result["keypoints"] = all_keypoints
    result[_SCORE_COL] = all_scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for keypoint description."""
    params = df.attrs.get("_params", {})
    max_points = int(params.get("max_points", 17))
    df = df.copy()
    df["prompt"] = (
        f"Identify up to {max_points} salient keypoints or landmarks in the image. "
        "For each keypoint return normalised coordinates (0.0-1.0 relative to image dimensions). "
        "Return a JSON array of objects with keys: "
        '"kpt_idx" (int, 0-based), "x" (float), "y" (float), "label" (descriptive name), "score" (float 0-1). '
        "Respond ONLY with the JSON array."
    )
    df["system_message"] = (
        "You are a precise keypoint detection assistant. "
        "Return only a valid JSON array of keypoint objects."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON array of keypoints."""
    params = result.attrs.get("_params", {})
    max_points = int(params.get("max_points", 17))
    all_keypoints, all_scores = [], []

    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            keypoints = []
            for item in arr[:max_points]:
                if not isinstance(item, dict):
                    continue
                keypoints.append({
                    "kpt_idx": int(item.get("kpt_idx", len(keypoints))),
                    "x": float(item.get("x", 0.5)),
                    "y": float(item.get("y", 0.5)),
                    "label": str(item.get("label", "")),
                    "score": float(item.get("score", 0.5)),
                })
            avg_score = sum(k["score"] for k in keypoints) / len(keypoints) if keypoints else 0.5
            all_keypoints.append(keypoints)
            all_scores.append(avg_score)
        except Exception:
            all_keypoints.append([])
            all_scores.append(0.0)

    result["keypoints"] = all_keypoints
    result[_SCORE_COL] = all_scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_keypt() -> PhysicalOperator:
    """Image Keypoint Detection: input image → (keypoints list, score).

    ScoreStage quality: average keypoint confidence from YOLO-Pose 17-point COCO skeleton.
    Falls back to VisionLanguage LLM for describing salient points when no person is detected.
    Output 'keypoints' column holds a list of dicts in a single MAP row.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ObjectDetection.Pose.nano),
                input_col_map={"input": "image"},
                post_process_fn=_spec_post,
                score_col=_SCORE_COL,
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=VisionLanguage.default),
                input_col_map={"input": "image"},
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
