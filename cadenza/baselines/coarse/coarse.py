"""
cadenza/baselines/coarse/coarse.py
────────────────────────────────────────
Static coarse baseline.

Replaces CADENZA's logical/physical planning with a *predeclared* policy
chosen by ``config.physical.optimize_for``. Execution still happens via
cadenza primitives (LLM adapter, embedding adapter), so the only thing
that changes between cadenza and coarse is *how the operator policy is
selected* — never query-specific, always pulled from a fixed table.

Profile mapping
───────────────
Filter / Join (cascade-able):
    quality:    90% LLM (mini), 10% decided by embedding similarity
    balanced:   50% LLM (mini), 50% by embedding
    efficiency: 10% LLM (mini), 90% by embedding

Map (no embedding cascade — generates new content per row):
    quality:    90% mini  / 10% nano
    balanced:   50% mini  / 50% nano
    efficiency: 10% mini  / 90% nano

Cascade row selection: rows whose embedding similarity to the instruction
is *closest to the decision threshold* (most uncertain) are sent to LLM;
the rest are decided by embedding alone. Map row partition is random with
a fixed seed for reproducibility.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cadenza.resource.tasks import TextEmbedding, TextGeneration

# Filter system prompt (mirrors orchestrator._direct_filter)
_FILTER_SYS = (
    "You are a binary classifier. Read the user's question carefully "
    "and respond with exactly one word: True or False."
)
# Map system prompt (mirrors orchestrator._direct_map)
_MAP_SYS = (
    "You answer the user's instruction directly and concisely. "
    "Do not add explanations or commentary unless the instruction asks for them."
)

logger = logging.getLogger(__name__)


# ── Profile → ratio table ──────────────────────────────────────────────────

_PROFILE_RATIOS: Dict[str, float] = {
    "quality":    0.9,
    "balanced":   0.5,
    "efficiency": 0.1,
}

# Cosine similarity threshold for embedding-only decisions on filter cascade.
_EMBED_THRESHOLD = 0.5


def _resolve_profile(config: Any) -> Tuple[str, float]:
    physical = getattr(config, "physical", None)
    profile = getattr(physical, "optimize_for", "balanced")
    if profile not in _PROFILE_RATIOS:
        raise ValueError(
            f"coarse baseline only supports profiles {sorted(_PROFILE_RATIOS)}, "
            f"got {profile!r}"
        )
    return profile, _PROFILE_RATIOS[profile]


# ── Prompt helpers (mirror orchestrator._direct_filter / _direct_map) ──────

def _df_to_docs(df: pd.DataFrame, cols: List[str]) -> List[Dict[str, Any]]:
    return df[cols].to_dict(orient="records")


def _format_row_text(doc: Dict[str, Any]) -> str:
    return "\n".join(f"{k}: {v}" for k, v in doc.items())


def _substitute(instruction: str, doc: Dict[str, Any], cols: List[str]) -> Tuple[str, bool]:
    text = instruction
    any_substituted = False
    for col in cols:
        placeholder = "{" + col + "}"
        if placeholder in text:
            text = text.replace(placeholder, str(doc.get(col, "")))
            any_substituted = True
    return text.rstrip(". \n\t"), any_substituted


def _build_filter_prompt_texts(
    instruction: str, df: pd.DataFrame, cols: List[str]
) -> List[str]:
    out: List[str] = []
    for doc in _df_to_docs(df, cols):
        substituted, any_sub = _substitute(instruction, doc, cols)
        if any_sub:
            out.append(substituted)
        else:
            out.append(f"Context:\n{_format_row_text(doc)}\n\nClaim: {substituted}")
    return out


def _parse_filter_answer(text: str) -> bool:
    if not text:
        return False
    head = text.strip().lower()
    if head.startswith("true"):
        return True
    if head.startswith("false"):
        return False
    return "true" in head


def _build_map_prompt_texts(
    instruction: str, df: pd.DataFrame, cols: List[str]
) -> List[str]:
    out: List[str] = []
    for doc in _df_to_docs(df, cols):
        substituted, any_sub = _substitute(instruction, doc, cols)
        if any_sub:
            out.append(substituted)
        else:
            out.append(f"Context:\n{_format_row_text(doc)}\n\nInstruction: {substituted}")
    return out


# ── Embedding helpers ──────────────────────────────────────────────────────

def _cosine_similarity(query_vec: np.ndarray, row_vecs: np.ndarray) -> np.ndarray:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    r = row_vecs / (np.linalg.norm(row_vecs, axis=1, keepdims=True) + 1e-10)
    return (r @ q).flatten()


def _row_text_for_embedding(doc: Dict[str, Any]) -> str:
    return " | ".join(f"{k}: {v}" for k, v in doc.items())


def _instruction_text_for_embedding(instruction: str, cols: List[str]) -> str:
    cleaned = instruction
    for col in cols:
        cleaned = cleaned.replace("{" + col + "}", "")
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned or instruction


def _embed_via_resource(embedder: Any, texts: List[str]) -> np.ndarray:
    """Run a list of texts through an embedding Resource via predict_batch."""
    in_df = pd.DataFrame({"text": texts})
    out_df = embedder.predict_batch(in_df)
    return np.asarray(out_df["embedding"].tolist())


def _generate_via_resource(
    lm_resource: Any, prompt_texts: List[str], system_message: str
) -> List[str]:
    """Run prompts through an LLM Resource via predict_batch."""
    in_df = pd.DataFrame({
        "prompt": prompt_texts,
        "system_message": [system_message] * len(prompt_texts),
    })
    out_df = lm_resource.predict_batch(in_df)
    return out_df["response"].tolist()


# ── Operation implementations ─────────────────────────────────────────────

def _coarse_filter(
    *,
    user_instruction: str,
    df: pd.DataFrame,
    input_cols: List[str],
    llm_ratio: float,
    lm_default: Any,
    embedder: Any,
) -> pd.DataFrame:
    n = len(df)
    if n == 0:
        return df.copy()

    # Embedding similarities (used to pick uncertain rows + decide non-LLM rows)
    docs = _df_to_docs(df, input_cols)
    row_texts = [_row_text_for_embedding(d) for d in docs]
    instr_text = _instruction_text_for_embedding(user_instruction, input_cols)

    instr_emb = _embed_via_resource(embedder, [instr_text])
    row_embs = _embed_via_resource(embedder, row_texts)

    sims = _cosine_similarity(instr_emb[0], row_embs)
    uncertainty = np.abs(sims - _EMBED_THRESHOLD)

    n_llm = int(round(n * llm_ratio))
    n_llm = max(0, min(n, n_llm))

    if n_llm >= n:
        llm_idx = np.arange(n)
        embed_idx = np.array([], dtype=int)
    elif n_llm == 0:
        llm_idx = np.array([], dtype=int)
        embed_idx = np.arange(n)
    else:
        order = np.argsort(uncertainty)  # ascending → most uncertain first
        llm_idx = order[:n_llm]
        embed_idx = order[n_llm:]

    # Embedding-decided: accept where similarity ≥ threshold
    embed_keep_idx = embed_idx[sims[embed_idx] >= _EMBED_THRESHOLD] if embed_idx.size else embed_idx

    # LLM-decided
    if llm_idx.size > 0:
        llm_subset = df.iloc[llm_idx].reset_index(drop=True)
        prompts = _build_filter_prompt_texts(user_instruction, llm_subset, input_cols)
        outputs = _generate_via_resource(lm_default, prompts, _FILTER_SYS)
        keep_mask = np.array([_parse_filter_answer(o) for o in outputs], dtype=bool)
        llm_keep_idx = llm_idx[keep_mask]
    else:
        llm_keep_idx = np.array([], dtype=int)

    keep_idx = np.sort(np.concatenate([embed_keep_idx, llm_keep_idx])).astype(int)
    logger.info(
        "[COARSE filter] n=%d llm=%d embed=%d kept=%d (llm_keep=%d, embed_keep=%d)",
        n, llm_idx.size, embed_idx.size, keep_idx.size, llm_keep_idx.size, embed_keep_idx.size,
    )
    return df.iloc[keep_idx].copy()


def _coarse_map(
    *,
    user_instruction: str,
    df: pd.DataFrame,
    input_cols: List[str],
    output_cols: List[str],
    mini_ratio: float,
    lm_default: Any,
    lm_fast: Any,
) -> pd.DataFrame:
    n = len(df)
    new_col = next((c for c in output_cols if c not in input_cols), None)
    if new_col is None:
        raise ValueError(
            f"coarse map: cannot infer new output column from "
            f"input_cols={input_cols} output_cols={output_cols}"
        )

    out = df.copy()
    out[new_col] = ""
    if n == 0:
        return out

    rng = np.random.default_rng(0)
    n_mini = int(round(n * mini_ratio))
    n_mini = max(0, min(n, n_mini))
    perm = rng.permutation(n)
    mini_idx = perm[:n_mini]
    fast_idx = perm[n_mini:]

    out_iloc = out.columns.get_loc(new_col)

    if mini_idx.size > 0:
        sub = df.iloc[mini_idx].reset_index(drop=True)
        prompts = _build_map_prompt_texts(user_instruction, sub, input_cols)
        outputs = _generate_via_resource(lm_default, prompts, _MAP_SYS)
        for i, idx in enumerate(mini_idx):
            out.iat[idx, out_iloc] = outputs[i]

    if fast_idx.size > 0:
        sub = df.iloc[fast_idx].reset_index(drop=True)
        prompts = _build_map_prompt_texts(user_instruction, sub, input_cols)
        outputs = _generate_via_resource(lm_fast, prompts, _MAP_SYS)
        for i, idx in enumerate(fast_idx):
            out.iat[idx, out_iloc] = outputs[i]

    logger.info(
        "[COARSE map] n=%d mini=%d nano=%d new_col=%s",
        n, mini_idx.size, fast_idx.size, new_col,
    )
    return out


# ── Public entry ──────────────────────────────────────────────────────────

def _is_filter_like(input_cols: List[str], output_cols: List[str]) -> bool:
    return list(input_cols) == list(output_cols)


def run_coarse_pipeline(
    *,
    user_instruction: str,
    input_cols: List[str],
    output_cols: List[str],
    df: pd.DataFrame,
    validation_data: Optional[pd.DataFrame] = None,
    ground_truth_data: Optional[pd.DataFrame] = None,
    config: Any,
    resource_manager: Any,
) -> pd.DataFrame:
    """
    Entry point for the static coarse baseline.

    Filter (input_cols == output_cols) → embedding cascade with LLM-mini for
    the most uncertain ``llm_ratio`` rows.

    Map (output_cols extends input_cols) → random partition between mini and
    nano per the profile's mini ratio.
    """
    profile, ratio = _resolve_profile(config)
    logger.info(
        "[COARSE] profile=%s ratio=%.2f rows=%d cols_in=%s cols_out=%s",
        profile, ratio, len(df), input_cols, output_cols,
    )

    lm_default = resource_manager.get(TextGeneration.default)

    if _is_filter_like(input_cols, output_cols):
        embedder = resource_manager.get(TextEmbedding.default)
        return _coarse_filter(
            user_instruction=user_instruction,
            df=df,
            input_cols=input_cols,
            llm_ratio=ratio,
            lm_default=lm_default,
            embedder=embedder,
        )

    lm_fast = resource_manager.get(TextGeneration.fast)
    return _coarse_map(
        user_instruction=user_instruction,
        df=df,
        input_cols=input_cols,
        output_cols=output_cols,
        mini_ratio=ratio,
        lm_default=lm_default,
        lm_fast=lm_fast,
    )
