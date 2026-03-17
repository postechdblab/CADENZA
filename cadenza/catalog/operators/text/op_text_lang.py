"""
OpTextLang — Language Detection operator.

Bindings:  {"input": "string"}
Outputs:   [language_code (string), score (float)]
op_type:   MAP

Stages:
  ScoreStage   (specialized)    : TextClassification.LanguageDetection.multilingual
                                   — FastText 217-language identifier
  AlwaysStage  (general_purpose): TextGeneration — LLM language identification
"""
from __future__ import annotations

import json
import re

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    PhysicalOperator,
    ResourceBackend,
    ScoreStage,
)
from cadenza.resource.tasks import TextClassification, TextGeneration


# ── specialized post-process ──────────────────────────────────────────────────

def _spec_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    result["language_code"] = raw.get("language", pd.Series(dtype=str)).fillna("und")
    result["score"] = pd.to_numeric(
        raw.get("score", pd.Series(dtype=float)), errors="coerce"
    ).fillna(0.5).clip(0.0, 1.0)
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    def _build(row):
        return (
            "Identify the language of the following text. "
            "Return the ISO 639-1 two-letter language code (e.g. 'en', 'fr', 'de', 'ja').\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with JSON: {"language_code": "<ISO 639-1>", "score": <0.0-1.0>}'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a language detection system. Return only valid JSON."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame, params: dict) -> pd.DataFrame:
    lang_list, score_list = [], []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            m = re.search(r"\{.*\}", str(resp), re.DOTALL)
            obj = json.loads(m.group(0)) if m else {}
            lang = str(obj.get("language_code", "und")).lower()[:5]
            sc = max(0.0, min(1.0, float(obj.get("score", 0.8))))
        except Exception:
            lang, sc = "und", 0.5
        lang_list.append(lang)
        score_list.append(sc)
    result["language_code"] = lang_list
    result["score"] = score_list
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_lang() -> PhysicalOperator:
    """Language Detection: input text → (language_code, score).

    ScoreStage quality: FastText confidence score (high = reliable detection).
    Falls back to LLM language identification for short or ambiguous text.
    """
    return PhysicalOperator(
        stages=[
            ScoreStage(
                role="specialized",
                backend=ResourceBackend(
                    spec=TextClassification.LanguageDetection.multilingual
                ),
                input_col_map={"input": "text"},
                post_process_fn=_spec_post,
                score_col="score",
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextGeneration.default),
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
