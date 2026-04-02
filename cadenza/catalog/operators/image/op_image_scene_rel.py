"""
OpImageSceneRel — Image Scene Relationship Graph operator.

Bindings:  {"input": "image (URL, path, or PIL Image)"}
Params:    max_relations (int, default=10) — maximum relations to return
           min_score (float, default=0.3)  — minimum confidence threshold
Outputs:   [subject (string), predicate (string), object (string), score (float)]
op_type:   FLAT_MAP

Intermediate column: _rel_rows — list of dicts per input row.
  Each dict: {"subject": str, "predicate": str, "object": str, "score": float}

Stages:
  EnrichmentStage (specialized) : ImageCaptioning.strong — BLIP-2 caption → _caption column
  AlwaysStage     (GP)          : VisionLanguage.default — multimodal LLM JSON triples
                                   (receives image + BLIP-2 caption as rich context)
"""
from __future__ import annotations

import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    EnrichmentStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.catalog.operators._parse import parse_json_array
from cadenza.resource.tasks import ImageCaptioning, VisionLanguage

_EXPLODE_COL = "_rel_rows"


# ── enrichment post-process ───────────────────────────────────────────────────

def _enrich_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Save BLIP-2 caption into _caption column for LLM context."""
    result["_caption"] = raw.get("caption", pd.Series(dtype=str)).fillna("")
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build VisionLanguage prompt for scene graph extraction, enriched by BLIP-2 caption."""
    max_relations = int((df["max_relations"].iloc[0] if "max_relations" in df.columns else 10))
    min_score = float((df["min_score"].iloc[0] if "min_score" in df.columns else 0.3))

    def _build(row):
        caption = str(row.get("_caption", "")).strip()
        caption_hint = f' A caption for this image: "{caption}".' if caption else ""
        return (
            f"Extract up to {max_relations} scene-graph relationships from this image."
            f"{caption_hint} "
            f"Only include relationships with confidence >= {min_score}. "
            "Return a JSON array where each item is: "
            '{"subject": "noun", "predicate": "UPPER_SNAKE_CASE_VERB", "object": "noun", "score": <0.0-1.0>}. '
            "Respond ONLY with the JSON array."
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise scene graph extractor. "
        "Return only a valid JSON array of subject-predicate-object triples."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse VisionLanguage JSON array of scene relations."""
    min_score = float((result["min_score"].iloc[0] if "min_score" in result.columns else 0.3))
    max_relations = int((result["max_relations"].iloc[0] if "max_relations" in result.columns else 10))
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
                sc = float(item.get("score", 0.5))
                if sc < min_score:
                    continue
                predicate = re.sub(r"\s+", "_", str(item.get("predicate", "")).upper())
                filtered.append({
                    "subject": str(item.get("subject", "")),
                    "predicate": predicate,
                    "object": str(item.get("object", "")),
                    "score": sc,
                })
            filtered = filtered[:max_relations]
            explode_rows.append(filtered if filtered else None)
        except Exception:
            explode_rows.append(None)

    result[_EXPLODE_COL] = explode_rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_image_scene_rel() -> PhysicalOperator:
    """Image Scene Relationship Graph: input image → (subject, predicate, object, score) rows.

    EnrichmentStage: BLIP-2 captioning enriches context with _caption column.
    AlwaysStage: VisionLanguage LLM extracts scene-graph triples, using the caption as hint.
    """
    return PhysicalOperator(
        stages=[
            EnrichmentStage(
                role="specialized",
                backend=ResourceBackend(spec=ImageCaptioning.strong),
                input_col_map={"input": "image"},
                post_process_fn=_enrich_post,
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
