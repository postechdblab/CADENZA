"""
OpTextTrans — Machine Translation operator.

Bindings:  {"input": "string"}
Const params: target_lang (string, e.g. "ko"|"en"|"ja"|"zh"|"fr"|"es"|"de")
Outputs:   [translation (string)]
op_type:   MAP

Stages:
  EnrichmentStage (specialized) : LanguageDetection.multilingual — adds _src_lang column (217 langs)
  BinaryStage     (specialized) : Translation.default — uses src_lang/tgt_lang FLORES codes
  AlwaysStage     (GP)          : TextGeneration.default — LLM translation fallback
"""
from __future__ import annotations

import pandas as pd

from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    EnrichmentStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration, Translation

# ── FLORES language code mapping ──────────────────────────────────────────────

_LANG_TO_FLORES: dict[str, str] = {
    # Top 30 languages by web prevalence + NLLB coverage
    "en": "eng_Latn",  "ko": "kor_Hang",  "ja": "jpn_Jpan",
    "zh": "zho_Hans",  "fr": "fra_Latn",  "es": "spa_Latn",
    "de": "deu_Latn",  "ar": "arb_Arab",  "pt": "por_Latn",
    "ru": "rus_Cyrl",  "it": "ita_Latn",  "nl": "nld_Latn",
    "pl": "pol_Latn",  "tr": "tur_Latn",  "vi": "vie_Latn",
    "th": "tha_Thai",  "hi": "hin_Deva",  "id": "ind_Latn",
    "ms": "zsm_Latn",  "sv": "swe_Latn",  "da": "dan_Latn",
    "no": "nob_Latn",  "fi": "fin_Latn",  "cs": "ces_Latn",
    "ro": "ron_Latn",  "hu": "hun_Latn",  "uk": "ukr_Cyrl",
    "el": "ell_Grek",  "he": "heb_Hebr",  "bn": "ben_Beng",
    "ta": "tam_Taml",  "te": "tel_Telu",  "ur": "urd_Arab",
    "fa": "pes_Arab",  "sw": "swh_Latn",  "tl": "tgl_Latn",
    "bg": "bul_Cyrl",  "hr": "hrv_Latn",  "sk": "slk_Latn",
    "lt": "lit_Latn",  "lv": "lvs_Latn",  "et": "est_Latn",
    "sr": "srp_Cyrl",  "ca": "cat_Latn",  "af": "afr_Latn",
    "my": "mya_Mymr",  "km": "khm_Khmr",  "lo": "lao_Laoo",
    "ne": "npi_Deva",  "si": "sin_Sinh",  "ka": "kat_Geor",
}

# Target language names for LLM prompt
_LANG_NAMES: dict[str, str] = {
    "en": "English",
    "ko": "Korean",
    "ja": "Japanese",
    "zh": "Chinese (Simplified)",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "ar": "Arabic",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
}

_DEFAULT_FLORES = "eng_Latn"


# ── enrichment (language detection) ──────────────────────────────────────────

def _enrich_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Map detected language_code to _src_lang FLORES code."""
    result["_src_lang"] = (
        raw.get("language_code", pd.Series(dtype=str))
        .fillna("en")
        .map(lambda code: _LANG_TO_FLORES.get(str(code).lower(), _DEFAULT_FLORES))
    )
    return result


# ── BinaryStage: translation ──────────────────────────────────────────────────

def _trans_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build src_lang (from _src_lang) and tgt_lang (from target_lang param)."""
    params = df.attrs.get("_params", {})
    target_lang = str(params.get("target_lang", "en")).lower()
    tgt_flores = _LANG_TO_FLORES.get(target_lang, _DEFAULT_FLORES)

    df = df.copy()
    # _src_lang was injected by EnrichmentStage into working_df
    df["src_lang"] = df.get("_src_lang", pd.Series([_DEFAULT_FLORES] * len(df), index=df.index))
    df["tgt_lang"] = tgt_flores
    return df


def _trans_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract translated_text → translation column."""
    result["translation"] = (
        raw.get("translated_text", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
    )
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM translation prompt with target language."""
    params = df.attrs.get("_params", {})
    target_lang = str(params.get("target_lang", "en")).lower()
    lang_name = _LANG_NAMES.get(target_lang, target_lang.upper())

    def _build(row):
        return (
            f"Translate the following text into {lang_name}. "
            "Preserve the original meaning and tone exactly.\n\n"
            f"Text: {row['input']}\n\n"
            "Translation:"
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        f"You are a professional translator. Translate the text into {lang_name} only. "
        "Do not add explanations."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Extract translation from LLM response."""
    params = result.attrs.get("_params", {})
    result["translation"] = (
        raw.get("response", pd.Series(dtype=str))
        .fillna("")
        .str.strip()
    )
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_trans() -> PhysicalOperator:
    """Machine Translation: input text + target_lang param → translated text.

    EnrichmentStage: detect source language → _src_lang (FLORES code).
    BinaryStage quality: translation column is non-null and non-empty.
    Falls back to LLM translation when specialized model fails.
    """
    return PhysicalOperator(
        stages=[
            # Step 1: Language detection — adds _src_lang to working_df
            EnrichmentStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.LanguageDetection.multilingual),
                input_col_map={"input": "text"},
                post_process_fn=_enrich_post,
            ),
            # Step 2: NLLB neural translation
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=Translation.default),
                input_col_map={"input": "text"},
                prepare_input_fn=_trans_prepare,
                post_process_fn=_trans_post,
                output_col="translation",
            ),
            # Step 3: LLM fallback
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextGeneration.default),
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="MAP",
    )
