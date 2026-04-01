"""
OpTextTable — Table Extraction operator.

Bindings:  {"input": "string"}
Outputs:   [tab_idx (int), row_idx (int), col_name (string), cell_text (string)]
op_type:   FLAT_MAP

Stages:
  BinaryStage  (specialized, FnBackend) : markdown/CSV/TSV table parser
  AlwaysStage  (general_purpose)        : TextGeneration LLM — handles unstructured / mixed-format tables

Intermediate column: _table_rows — list of dicts per input row.
  Each dict: {"tab_idx": int, "row_idx": int, "col_name": str, "cell_text": str}
  None when no tables found (quality = 0.0 for cascade).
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

_EXPLODE_COL = "_table_rows"


# ── table parsers ─────────────────────────────────────────────────────────────

def _split_pipe(line: str) -> list[str]:
    """Split a pipe-delimited line into cells, stripping leading/trailing |."""
    parts = [p.strip() for p in line.strip().split("|")]
    if parts and parts[0] == "":
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    return parts


def _is_md_sep(line: str, min_cols: int = 2) -> bool:
    """Return True if line is a markdown table separator (e.g. |---|---|)."""
    if "|" not in line:
        return False
    cells = _split_pipe(line)
    if len(cells) < min_cols:
        return False
    return all(re.match(r"^:?-{1,}:?$", c.strip()) for c in cells if c.strip())


def _parse_markdown_tables(text: str, min_rows: int = 1, min_cols: int = 2) -> list[dict]:
    """Parse GitHub-Flavored Markdown tables into cell records."""
    lines = text.splitlines()
    records: list[dict] = []
    tab_idx = 0
    i = 0

    while i + 1 < len(lines):
        if "|" in lines[i] and _is_md_sep(lines[i + 1], min_cols):
            header_cells = _split_pipe(lines[i])
            if len(header_cells) < min_cols:
                i += 1
                continue
            # Normalise header names
            cols = [c if c else f"col{k + 1}" for k, c in enumerate(header_cells)]
            j = i + 2
            rows: list[list[str]] = []
            while j < len(lines) and "|" in lines[j] and not _is_md_sep(lines[j]):
                rows.append(_split_pipe(lines[j]))
                j += 1
            if len(rows) >= min_rows:
                for r_idx, row in enumerate(rows):
                    for k, col in enumerate(cols):
                        cell = row[k] if k < len(row) else ""
                        records.append({
                            "tab_idx": tab_idx,
                            "row_idx": r_idx,
                            "col_name": col,
                            "cell_text": cell,
                        })
                tab_idx += 1
            i = j
        else:
            i += 1

    return records


def _parse_delimited_tables(
    text: str, min_rows: int = 2, min_cols: int = 2
) -> list[dict]:
    """Parse CSV/TSV tables (consistent delimiter, ≥min_rows lines).

    Uses Python's csv module for comma-delimited text to correctly handle
    quoted fields (e.g. ``"Smith, John",42``).
    """
    import csv
    import io

    lines = [ln for ln in text.splitlines() if ln.strip()]
    records: list[dict] = []
    tab_idx = 0
    seen_row_keys: set = set()  # deduplicate across delimiters

    for delim in ("\t", ","):
        if delim == ",":
            # Use csv module to handle quoted fields
            parsed_lines = []
            reader = csv.reader(io.StringIO("\n".join(lines)))
            for row in reader:
                parsed_lines.append(row)
            counts = [len(row) - 1 for row in parsed_lines]
        else:
            parsed_lines = [[c.strip() for c in ln.split(delim)] for ln in lines]
            counts = [ln.count(delim) for ln in lines]

        i = 0
        while i < len(parsed_lines):
            if counts[i] < min_cols - 1:
                i += 1
                continue
            n_cols = counts[i]
            j = i
            while j < len(parsed_lines) and counts[j] == n_cols:
                j += 1
            block = parsed_lines[i:j]
            if len(block) < min_rows:
                i = j
                continue
            # Deduplicate: skip if same header was already parsed by another delimiter
            header_key = tuple(c.strip() for c in block[0])
            if header_key in seen_row_keys:
                i = j
                continue
            seen_row_keys.add(header_key)
            # First row = header
            cols = [c.strip() if c.strip() else f"col{k + 1}" for k, c in enumerate(block[0])]
            for r_idx, row_cells in enumerate(block[1:]):
                for k, col in enumerate(cols):
                    cell = row_cells[k].strip() if k < len(row_cells) else ""
                    records.append({
                        "tab_idx": tab_idx,
                        "row_idx": r_idx,
                        "col_name": col,
                        "cell_text": cell,
                    })
            tab_idx += 1
            i = j

    return records



# ── specialized FnBackend ─────────────────────────────────────────────────────

def _spec_fn(df: pd.DataFrame) -> pd.DataFrame:
    """FnBackend: markdown + CSV/TSV table parsing."""
    rows = []
    for text in df.get("input", pd.Series(dtype=str)).fillna(""):
        records = _parse_markdown_tables(text) + _parse_delimited_tables(text)
        rows.append(records if records else None)
    return pd.DataFrame({_EXPLODE_COL: rows}, index=df.index)


# ── GP prepare / post-process (LLM) ──────────────────────────────────────────

def _gp_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build LLM prompt for extracting tabular data from unstructured text."""
    params = df.attrs.get("_params", {})
    def _build(row):
        return (
            "Extract all tabular data from the following text, including unstructured tables "
            "(e.g. 'Name: Alice, Score: 95'), HTML-like tables, and mixed-format lists. "
            "Return a JSON array of cell records. Each record: "
            '{"tab_idx": <int>, "row_idx": <int>, "col_name": "<header>", "cell_text": "<value>"}. '
            "Use tab_idx=0 for the first table, incrementing for each additional table. "
            "Respond ONLY with the JSON array, or [] if no tabular data exists.\n\n"
            f"Text:\n{row['input']}"
        )
    df = df.copy()
    df["prompt"] = df.apply(_build, axis=1)
    df["system_message"] = (
        "You are a precise table extraction assistant. "
        "Return only a valid JSON array of cell records."
    )
    return df


def _gp_post(raw: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    """Parse LLM JSON array of cell records into _table_rows."""
    params = result.attrs.get("_params", {})
    rows = []
    for resp in raw.get("response", pd.Series(dtype=str)).fillna(""):
        try:
            arr = parse_json_array(resp)
            if not isinstance(arr, list):
                arr = []
            records = [
                {
                    "tab_idx": int(item.get("tab_idx", 0)),
                    "row_idx": int(item.get("row_idx", 0)),
                    "col_name": str(item.get("col_name", "")),
                    "cell_text": str(item.get("cell_text", "")),
                }
                for item in arr
                if isinstance(item, dict)
            ]
            rows.append(records if records else None)
        except Exception:
            rows.append(None)
    result[_EXPLODE_COL] = rows
    return result


# ── factory ───────────────────────────────────────────────────────────────────

def make_op_text_table() -> PhysicalOperator:
    """Table Extraction: input text → (tab_idx, row_idx, col_name, cell_text) rows.

    BinaryStage quality: non-null cell record list (0.0 if no structured tables found).
    Falls back to LLM for unstructured / mixed-format tables that regex parsers can't handle.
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
