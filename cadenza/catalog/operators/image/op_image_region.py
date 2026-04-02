"""
OpImageRegion — Image Region Segmentation operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    min_pixel_ratio (float, default=0.01) — minimum fraction of image pixels
Outputs:   [label (string), pixel_ratio (float), label_id (int)]
op_type:   FLAT_MAP

Intermediate column: _region_rows — list of dicts per input row.
  Each dict: {"label": str, "pixel_ratio": float, "label_id": int}
  None when no regions pass the threshold (quality = 0.0 → cascade to GP).

Stages:
  BinaryStage  (specialized)    : ImageSegmentation.semantic — Mask2Former (ADE20K)
  AlwaysStage  (general_purpose): VisionLanguage.default — multimodal LLM JSON
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.catalog.operators._parse import parse_json_array
from cadenza.resource.tasks import ImageSegmentation, VisionLanguage

_EXPLODE_COL = "_region_rows"


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Convert Mask2Former segments to explode-col format."""
    min_ratio = float((result["min_pixel_ratio"].iloc[0] if "min_pixel_ratio" in result.columns else 0.01))
    explode_rows = []

    for segments in raw.get("segments", pd.Series(dtype=object)):
        if not isinstance(segments, list) or not segments:
            explode_rows.append(None)
            continue

        filtered = []
        for seg in segments:
            if hasattr(seg, "__dict__"):
                seg = vars(seg)
            if not isinstance(seg, dict):
                continue
            ratio = float(seg.get("pixel_ratio", 0.0))
            if ratio < min_ratio:
                continue
            filtered.append({
                "label": str(seg.get("label", "")),
                "pixel_ratio": round(ratio, 4),
                "label_id": int(seg.get("label_id", -1)),
            })

        explode_rows.append(filtered if filtered else None)

    result[_EXPLODE_COL] = explode_rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for image region description."""
    min_ratio = float((df["min_pixel_ratio"].iloc[0] if "min_pixel_ratio" in df.columns else 0.01))
    df = df.copy()
    df["prompt"] = (
        "Describe all major semantic regions visible in the image. "
        f"Only include regions covering more than {min_ratio * 100:.1f}% of the image. "
        'Return a JSON array where each item is: '
        '{"label": "region_name", "pixel_ratio": <fraction 0.0-1.0>}. '
        "Respond ONLY with the JSON array."
    )
    df["system_message"] = (
        "You are a semantic image analysis assistant. "
        "Return only a valid JSON array of image regions."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON array of image regions."""
    min_ratio = float((result["min_pixel_ratio"].iloc[0] if "min_pixel_ratio" in result.columns else 0.01))
    explode_rows = []

    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = []
            for item in arr:
                if not isinstance(item, dict):
                    continue
                ratio = float(item.get("pixel_ratio", 0.0))
                if ratio < min_ratio:
                    continue
                filtered.append({
                    "label": str(item.get("label", "")),
                    "pixel_ratio": round(min(1.0, max(0.0, ratio)), 4),
                    "label_id": int(item.get("label_id", -1)),
                })
            explode_rows.append(filtered if filtered else None)
        except Exception:
            explode_rows.append(None)

    result[_EXPLODE_COL] = explode_rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_region() -> PhysicalOperator:
    """Image Region Segmentation: input image → (label, pixel_ratio, label_id) rows.

    BinaryStage quality: non-null region list (Mask2Former ADE20K 150 classes).
    Falls back to VisionLanguage LLM for describing image regions.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageSegmentation.semantic),
                input_col_map={"input": "image"},
                post_process_fn=_spec_post,
                output_col=_EXPLODE_COL,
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
