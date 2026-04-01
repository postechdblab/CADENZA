"""
OpTextSplit — Text Segmentation operator.

Bindings:  {"input": "string"}
Const params: strategy ("auto"|"char"|"token"|"sentence"|"markdown_header", default "auto"),
              max_segments (int, default 10000)
Outputs:   [seg_idx (int), content (string)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized, FnBackend) : strategy-based text splitting
  AlwaysStage  (general_purpose)        : TextGeneration — LLM semantic splitting

Quality: 1.0 if >1 segments found, 0.0 if only 1 segment (fall back to LLM for structure).
Intermediate column: _split_rows — list of dicts per input row.
  Each dict: {"seg_idx": int, "content": str}
"""
from __future__ import annotations

import re

import pandas as pd

from cadenza.catalog.operators._parse import parse_json_array
from cadenza.catalog.physical_operator import (
    AlwaysStage,
    BinaryStage,
    FnBackend,
    PhysicalOperator,
    ResourceBackend,
)
from cadenza.resource.tasks import TextGeneration

_EXPLODE_COL = "_split_rows"

# ── splitting strategies ───────────────────────────────────────────────────────

_HEADER_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*$")


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _split_tokens(text: str) -> list[str]:
    toks = re.findall(r"\S+", text)
    return toks if toks else [text]


def _split_chars(text: str) -> list[str]:
    return list(text) if text else [""]


def _split_markdown(text: str) -> list[str]:
    """Split by markdown headers, returning 'heading: body' segments."""
    matches = list(_HEADER_RE.finditer(text))
    if not matches:
        return [text.strip()]
    segments = []
    for i, m in enumerate(matches):
        heading = m.group(1).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        seg = f"{heading}: {body}" if body else heading
        segments.append(seg)
    return segments if segments else [text.strip()]


def _auto_split(text: str) -> list[str]:
    """Auto-detect: markdown headers → sentence → whole text."""
    if _HEADER_RE.search(text):
        segs = _split_markdown(text)
        if len(segs) > 1:
            return segs
    segs = _split_sentences(text)
    return segs if len(segs) > 1 else [text.strip()]


_STRATEGY_FNS = {
    "sentence":        _split_sentences,
    "token":           _split_tokens,
    "char":            _split_chars,
    "markdown_header": _split_markdown,
    "auto":            _auto_split,
}


def _do_split(text: str, strategy: str) -> list[str]:
    fn = _STRATEGY_FNS.get(strategy, _auto_split)
    return fn(text) or [text]


# ── specialized ───────────────────────────────────────────────────────────────

def _spec_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Inject strategy and max_segments params as columns for FnBackend access."""
    params = df.attrs.get("_params", {})
    df = df.copy()
    df["_strategy"] = str(params.get("strategy", "auto"))
    df["_max_segments"] = int(params.get("max_segments", 10000))
    return df


def _spec_fn(df: pd.DataFrame) -> pd.DataFrame:
    """FnBackend: strategy-based text splitting."""
    rows = []
    for _, row in df.iterrows():
        text = str(row.get("input", ""))
        strategy = str(row.get("_strategy", "auto"))
        max_seg = int(row.get("_max_segments", 10000))
        segs = _do_split(text, strategy)[:max_seg]
        if len(segs) > 1:
            rows.append([{"seg_idx": i, "content": seg} for i, seg in enumerate(segs)])
        else:
            # Only 1 segment = no structure found → quality 0.0 → cascade to LLM
            rows.append(None)
    return pd.DataFrame({_EXPLODE_COL: rows}, index=df.index)


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for semantic text segmentation."""
    params = df.attrs.get("_params", {})
    max_segs = int(params.get("max_segments", 10))
    if max_segs > 20:
        max_segs = 20

    def _build(row):
        return (
            f"Split the following text into up to {max_segs} meaningful segments. "
            "Return a JSON array with each segment as an object with keys: "
            "seg_idx (int, starting 0) and content (the segment text).\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"seg_idx": 0, "content": "..."}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise text segmenter. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of segments into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for i, resp in enumerate(raw.get("response", pd.Series(dtype=str)).fillna("")):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = [
                {"seg_idx": int(item.get("seg_idx", j)), "content": str(item.get("content", ""))}
                for j, item in enumerate(arr)
                if isinstance(item, dict) and "content" in item
            ]
            if not filtered:
                # Fallback: return input as single segment
                text = str(result["input"].iloc[i]) if "input" in result.columns else ""
                filtered = [{"seg_idx": 0, "content": text}]
            rows.append(filtered)
        except Exception:
            text = str(result["input"].iloc[i]) if "input" in result.columns else ""
            rows.append([{"seg_idx": 0, "content": text}])
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_split() -> PhysicalOperator:
    """Text Segmentation: input text → (seg_idx, content) rows.

    BinaryStage quality: 1.0 if >1 segments found, 0.0 if only 1 (no structure).
    Falls back to LLM semantic splitting when heuristic finds no structure.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=FnBackend(fn=_spec_fn),
                prepare_input_fn=_spec_prepare,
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
