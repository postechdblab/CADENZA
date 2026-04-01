"""
OpTextClaim — Claim Verification operator.

Bindings:  {"input": "string"}
Const params: min_chars (int, default 12), max_claims (int, default 5)
Outputs:   [claim_text (string), verdict (string), evidence_text (string), score (float)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized)    : TextClassification.NLI.default
    — splits input into sentences, runs NLI(premise=full_text, hypothesis=sentence)
    — verdict: SUPPORTED / REFUTED / NOT_ENOUGH_EVIDENCE
  AlwaysStage  (general_purpose): TextGeneration — LLM claim extraction

Intermediate column: _claim_rows — list of dicts per input row.
  Each dict: {"claim_text": str, "verdict": str, "evidence_text": str, "score": float}
  None when no claims extracted (quality = 0.0 for cascade).
"""
from __future__ import annotations

import re

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_array
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextClassification, TextGeneration

_EXPLODE_COL = "_claim_rows"

_NLI_TO_VERDICT = {
    "entailment": "SUPPORTED",
    "contradiction": "REFUTED",
    "neutral": "NOT_ENOUGH_EVIDENCE",
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _split_sentences(text: str, min_chars: int) -> list[str]:
    """Split text into sentences, filtering by minimum character length."""
    parts = re.split(r"(?<=[.!?])\s+|[\n\r]+", str(text))
    return [p.strip() for p in parts if len(p.strip()) >= min_chars]


# ── specialized prepare / post-process ───────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Split input into sentences and build NLI pairs.

    Creates premise (full text) and hypothesis (each sentence) columns.
    Since this is a 1→N expansion at the prepare stage, we tile the dataframe.
    """
    params = df.attrs.get("_params", {})
    min_chars = int(params.get("min_chars", 12))
    max_claims = int(params.get("max_claims", 5))

    all_premises, all_hypotheses, all_sources = [], [], []
    for idx, row in df.iterrows():
        text = str(row.get("input", ""))
        sentences = _split_sentences(text, min_chars)[:max_claims]
        if not sentences:
            sentences = [text] if len(text) >= min_chars else []
        for sent in sentences:
            all_premises.append(text)
            all_hypotheses.append(sent)
            all_sources.append(idx)

    if not all_premises:
        # Return empty df with correct columns
        return pd.DataFrame({"premise": [], "hypothesis": [], "_src_idx": []})

    return pd.DataFrame({
        "premise": all_premises,
        "hypothesis": all_hypotheses,
        "_src_idx": all_sources,
    })


def _spec_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Map NLI output to verdict/score and aggregate back per original row."""
    params = result.attrs.get("_params", {})
    # raw has per-sentence NLI results (expanded by _spec_prepare)
    # result is the original-shape DataFrame
    # We need to group by _src_idx and build list-of-dicts per original row

    if "_src_idx" not in raw.columns:
        result[_EXPLODE_COL] = [None] * len(result)
        return result

    # Build claims per source row
    claims_by_src: dict = {}
    for i, (label, scores_dict, hypothesis) in enumerate(zip(
        raw.get("label", pd.Series(dtype=str)).fillna("neutral"),
        raw.get("scores", pd.Series(dtype=object)),
        raw.get("hypothesis", pd.Series(dtype=str)).fillna(""),
    )):
        src_idx = raw["_src_idx"].iloc[i]
        verdict = _NLI_TO_VERDICT.get(str(label).lower(), "NOT_ENOUGH_EVIDENCE")
        # Extract score for the predicted label
        if isinstance(scores_dict, dict):
            sc = float(scores_dict.get(str(label).lower(), 0.5))
        else:
            sc = 0.5
        premise = raw.get("premise", pd.Series(dtype=str)).fillna("").iloc[i]
        claims_by_src.setdefault(src_idx, []).append({
            "claim_text": str(hypothesis),
            "verdict": verdict,
            "evidence_text": str(premise),
            "score": float(sc),
        })

    rows = []
    for idx in result.index:
        claims = claims_by_src.get(idx)
        rows.append(claims if claims else None)
    result[_EXPLODE_COL] = rows
    return result


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for claim extraction and verification."""
    params = df.attrs.get("_params", {})
    max_claims = int(params.get("max_claims", 5))

    def _build(row):
        return (
            f"Extract up to {max_claims} factual claims from the following text "
            "and determine whether each claim is supported, refuted, or undetermined "
            "based on the text itself.\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"claim_text": "...", '
            '"verdict": "SUPPORTED|REFUTED|NOT_ENOUGH_EVIDENCE", '
            '"evidence_text": "...", "score": <0.0-1.0>}, ...]'
        )

    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise fact-checker. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of claims into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    _VALID_VERDICTS = {"SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE"}
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = []
            for item in arr:
                if isinstance(item, dict) and "claim_text" in item:
                    verdict = str(item.get("verdict", "NOT_ENOUGH_EVIDENCE")).upper()
                    if verdict not in _VALID_VERDICTS:
                        verdict = "NOT_ENOUGH_EVIDENCE"
                    filtered.append({
                        "claim_text": str(item.get("claim_text", "")),
                        "verdict": verdict,
                        "evidence_text": str(item.get("evidence_text", "")),
                        "score": float(item.get("score", 0.5)),
                    })
            rows.append(filtered if filtered else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_claim() -> PhysicalOperator:
    """Claim Verification: input text → (claim_text, verdict, evidence_text, score) rows.

    BinaryStage quality: non-null claim list (0.0 if no claims found).
    Falls back to LLM claim extraction when NLI stage fails.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=ResourceBackend(spec=TextClassification.NLI.default),
                prepare_input_fn=_spec_prepare,
                post_process_fn=_spec_post,
                output_col=_EXPLODE_COL,
            ),
            AlwaysStage(
                role="general_purpose",
                backend=ResourceBackend(spec=TextGeneration.default),
                prepare_input_fn=_gp_prepare,
                post_process_fn=_gp_post,
            ),
        ],
        op_type="FLAT_MAP",
        explode_col=_EXPLODE_COL,
    )
