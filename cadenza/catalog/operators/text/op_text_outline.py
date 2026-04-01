"""
OpTextOutline — Document Outline Extraction operator.

Bindings:  {"input": "string"}
Outputs:   [sec_idx (int), parent_idx (int), level (int), title (string), content (string)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized, FnBackend) : header pattern extraction
    (markdown ## / numbered 1. / letter A. / roman I.)
  AlwaysStage  (general_purpose)        : TextGeneration — LLM structure extraction

Quality: 1.0 if >1 sections found, 0.0 if only 1 section (no heading structure).
Intermediate column: _outline_rows — list of dicts per input row.
  Each dict: {"sec_idx": int, "parent_idx": int, "level": int, "title": str, "content": str}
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

_EXPLODE_COL = "_outline_rows"

# ── header patterns ───────────────────────────────────────────────────────────

_MD_RE  = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
_NUM_RE = re.compile(r"^\s{0,3}(\d+(?:\.\d+)*)[.)]?\s+(.*\S)\s*$")
_LET_RE = re.compile(r"^\s{0,3}([A-Z])\.\s+(.*\S)\s*$")
_ROM_RE = re.compile(r"^\s{0,3}([IVXLCDM]{1,8})\.\s+(.*\S)\s*$")


def _parse_sections(text: str) -> list[dict]:
    """Extract outline sections from text using heading patterns."""
    if not isinstance(text, str) or not text.strip():
        return [{"sec_idx": 0, "parent_idx": -1, "level": 1, "title": "", "content": ""}]

    lines = text.splitlines()
    headers: list[tuple[int, int, str]] = []  # (line_idx, level, title)

    for i, line in enumerate(lines):
        m = _MD_RE.match(line)
        if m:
            headers.append((i, len(m.group(1)), m.group(2).strip()))
            continue
        m = _NUM_RE.match(line)
        if m:
            headers.append((i, m.group(1).count(".") + 1, m.group(2).strip()))
            continue
        m = _LET_RE.match(line)
        if m:
            headers.append((i, 1, m.group(2).strip()))
            continue
        m = _ROM_RE.match(line)
        if m:
            # Only match uppercase roman numerals not followed by lowercase (avoids 'I am')
            if not re.match(r"[IVXLCDM]+\s+[a-z]", line):
                headers.append((i, 1, m.group(2).strip()))

    if not headers:
        # No structure: return single section with first non-empty line as title
        non_empty = [l.strip() for l in lines if l.strip()]
        title = non_empty[0] if non_empty else ""
        content = "\n".join(non_empty[1:]).strip() if len(non_empty) > 1 else ""
        return [{"sec_idx": 0, "parent_idx": -1, "level": 1, "title": title, "content": content}]

    sections = []
    stack: dict[int, int] = {}  # level → sec_idx

    for j, (line_idx, level, title) in enumerate(headers):
        next_line_idx = headers[j + 1][0] if j + 1 < len(headers) else len(lines)
        body = "\n".join(lines[line_idx + 1:next_line_idx]).strip()

        # Find parent: nearest ancestor at lower level
        parent = -1
        for lvl in range(level - 1, 0, -1):
            if lvl in stack:
                parent = stack[lvl]
                break

        # Remove stale siblings
        for k in list(stack.keys()):
            if k >= level:
                del stack[k]

        sec_idx = len(sections)
        stack[level] = sec_idx
        sections.append({
            "sec_idx": sec_idx,
            "parent_idx": parent,
            "level": level,
            "title": title,
            "content": body,
        })

    return sections


# ── specialized ───────────────────────────────────────────────────────────────

def _spec_fn(df: pd.DataFrame) -> pd.DataFrame:
    """FnBackend: outline extraction via header pattern matching."""
    rows = []
    for text in df.get("input", pd.Series(dtype=str)).fillna(""):
        sections = _parse_sections(str(text))
        if len(sections) > 1:
            rows.append(sections)
        else:
            # Only 1 section = no heading structure → quality 0.0 → cascade to LLM
            rows.append(None)
    return pd.DataFrame({_EXPLODE_COL: rows}, index=df.index)


# ── GP prepare / post-process ─────────────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for document outline extraction."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Extract the outline structure of the following document. "
            "For each section or heading, provide: sec_idx (int, starting 0), "
            "parent_idx (int, -1 for top-level), level (int, 1=top), "
            "title (string), content (section body text).\n\n"
            f"Text: {row['input']}\n\n"
            'Respond ONLY with a JSON array: [{"sec_idx": 0, "parent_idx": -1, '
            '"level": 1, "title": "...", "content": "..."}, ...]'
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise document structure extractor. Return only a valid JSON array."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of sections into list-of-dicts for explode_col."""
    params = result.attrs.get("_params", {})
    rows = []
    for i, resp in enumerate(raw.get("response", pd.Series(dtype=str)).fillna("")):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            filtered = [
                {
                    "sec_idx":    int(item.get("sec_idx", j)),
                    "parent_idx": int(item.get("parent_idx", -1)),
                    "level":      int(item.get("level", 1)),
                    "title":      str(item.get("title", "")),
                    "content":    str(item.get("content", "")),
                }
                for j, item in enumerate(arr)
                if isinstance(item, dict) and "title" in item
            ]
            if not filtered:
                text = str(result["input"].iloc[i]) if "input" in result.columns else ""
                filtered = [{"sec_idx": 0, "parent_idx": -1, "level": 1, "title": "", "content": text}]
            rows.append(filtered)
        except Exception:
            text = str(result["input"].iloc[i]) if "input" in result.columns else ""
            rows.append([{"sec_idx": 0, "parent_idx": -1, "level": 1, "title": "", "content": text}])
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_outline() -> PhysicalOperator:
    """Document Outline Extraction: input text → (sec_idx, parent_idx, level, title, content) rows.

    BinaryStage quality: 1.0 if >1 sections found, 0.0 if only 1 section (no structure).
    Falls back to LLM structure extraction when no heading patterns detected.
    """
    return PhysicalOperator(
        stages=[
            BinaryStage(
                role="specialized",
                backend=FnBackend(fn=_spec_fn),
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
