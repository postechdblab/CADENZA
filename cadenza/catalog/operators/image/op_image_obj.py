"""
OpImageObj — Object Detection operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    labels (list[str], optional) — filter to specific object classes
           min_score (float, default=0.3) — minimum detection confidence
           max_objects (int, default=20)  — maximum detections per image
Outputs:   [label (string), score (float), bbox (dict: x1,y1,x2,y2)]
op_type:   FLAT_MAP

Intermediate column: _obj_rows — list of dicts per input row.
  Each dict: {"label": str, "score": float, "bbox": {"x1":f, "y1":f, "x2":f, "y2":f}}
  None when no objects pass the filters (quality = 0.0 → cascade to GP).

Stages:
  ScoreStage   (specialized)    : ObjectDetection.General.small — YOLOv8s (mAP 44.9)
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

_EXPLODE_COL = "_obj_rows"
_AVG_SCORE_COL = "_avg_score"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert YOLO object list to explode-col + avg score."""
    min_score = float((result["min_score"].iloc[0] if "min_score" in result.columns else 0.3))
    max_objects = int((result["max_objects"].iloc[0] if "max_objects" in result.columns else 20))
    filter_labels = {str(l).lower() for l in (result["labels"].iloc[0] if "labels" in result.columns else [])}

    explode_rows, avg_scores = [], []

    for objects in raw.get("objects", pd.Series(dtype=object)):
        if not isinstance(objects, list) or not objects:
            explode_rows.append(None)
            avg_scores.append(0.0)
            continue

        filtered = []
        for obj in objects:
            if hasattr(obj, "__dict__"):
                obj = vars(obj)
            if not isinstance(obj, dict):
                continue
            lbl = str(obj.get("label", ""))
            sc = float(obj.get("score", 0.0))
            if sc < min_score:
                continue
            if filter_labels and lbl.lower() not in filter_labels:
                continue
            box = obj.get("box", {})
            if hasattr(box, "__dict__"):
                box = vars(box)
            bbox = {
                "x1": float(box.get("x1", 0)),
                "y1": float(box.get("y1", 0)),
                "x2": float(box.get("x2", 0)),
                "y2": float(box.get("y2", 0)),
            } if isinstance(box, dict) else {"x1": 0, "y1": 0, "x2": 0, "y2": 0}
            filtered.append({"label": lbl.upper().replace(" ", "_"), "score": sc, "bbox": bbox})

        filtered = filtered[:max_objects]
        if filtered:
            avg_sc = sum(f["score"] for f in filtered) / len(filtered)
            explode_rows.append(filtered)
            avg_scores.append(avg_sc)
        else:
            explode_rows.append(None)
            avg_scores.append(0.0)

    result[_EXPLODE_COL] = explode_rows
    result[_AVG_SCORE_COL] = avg_scores
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for object detection."""
    min_score = float((df["min_score"].iloc[0] if "min_score" in df.columns else 0.3))
    max_objects = int((df["max_objects"].iloc[0] if "max_objects" in df.columns else 20))
    labels = list((df["labels"].iloc[0] if "labels" in df.columns else []))
    label_hint = f" Focus on: {labels}." if labels else ""

    df = df.copy()
    df["prompt"] = (
        f"Detect all objects in the image.{label_hint} "
        f"Return a JSON array of up to {max_objects} detections with confidence >= {min_score}. "
        'Each item: {"label": "OBJECT_NAME", "score": <0.0-1.0>, '
        '"bbox": {"x1": <left>, "y1": <top>, "x2": <right>, "y2": <bottom>}} '
        "(normalised 0.0-1.0 pixel coordinates). "
        "Respond ONLY with the JSON array."
    )
    df["system_message"] = (
        "You are a precise object detection assistant. "
        "Return only a valid JSON array. Use [] if no objects are present."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON array of detections."""
    min_score = float((result["min_score"].iloc[0] if "min_score" in result.columns else 0.3))
    max_objects = int((result["max_objects"].iloc[0] if "max_objects" in result.columns else 20))
    filter_labels = {str(l).lower() for l in (result["labels"].iloc[0] if "labels" in result.columns else [])}

    explode_rows, avg_scores = [], []

    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = []
            for det in arr:
                if not isinstance(det, dict):
                    continue
                lbl = str(det.get("label", ""))
                sc = float(det.get("score", 0.5))
                if sc < min_score:
                    continue
                if filter_labels and lbl.lower() not in filter_labels:
                    continue
                bbox_raw = det.get("bbox", {})
                bbox = {
                    "x1": float(bbox_raw.get("x1", 0)),
                    "y1": float(bbox_raw.get("y1", 0)),
                    "x2": float(bbox_raw.get("x2", 0)),
                    "y2": float(bbox_raw.get("y2", 0)),
                } if isinstance(bbox_raw, dict) else {"x1": 0, "y1": 0, "x2": 0, "y2": 0}
                filtered.append({"label": lbl.upper().replace(" ", "_"), "score": sc, "bbox": bbox})
            filtered = filtered[:max_objects]
            if filtered:
                avg_sc = sum(f["score"] for f in filtered) / len(filtered)
                explode_rows.append(filtered)
                avg_scores.append(avg_sc)
            else:
                explode_rows.append(None)
                avg_scores.append(0.0)
        except Exception:
            explode_rows.append(None)
            avg_scores.append(0.0)

    result[_EXPLODE_COL] = explode_rows
    result[_AVG_SCORE_COL] = avg_scores
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_obj() -> PhysicalOperator:
    """Object Detection: input image → (label, score, bbox) rows.

    ScoreStage quality: average detection confidence (0.0 when no detections).
    Falls back to VisionLanguage LLM when YOLO finds no relevant objects.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(spec=ObjectDetection.General.small),
                input_col_map={"input": "image"},
                post_process_fn=_spec_post,
                score_col=_AVG_SCORE_COL,
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=VisionLanguage.default),
                input_col_map={"input": "image"},
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="FLAT_MAP",
        explode_col=_EXPLODE_COL,
    )
