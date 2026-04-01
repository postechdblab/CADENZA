"""
execution/exprs.py
────────────────────────────────
Expression evaluation + helper node executors.

This file is the SINGLE SOURCE OF TRUTH for what the engine supports.
Spec dicts (_MAP_FN_SPECS, _FILTER_FN_SPECS, _AGG_SPECS, _FLAT_MAP_FN_SPECS)
declare every supported function/op with metadata. SUPPORTED_* frozensets are
auto-derived from them.

validate.py and capability.py import from here — they never redefine these sets.
To add a new function: add an entry to the spec dict + implement in execution code.

Exported (specs + frozensets):
  _MAP_FN_SPECS, _FILTER_FN_SPECS, _AGG_SPECS, _FLAT_MAP_FN_SPECS
  SUPPORTED_MAP_FNS, SUPPORTED_FILTER_FNS, SUPPORTED_AGG_TYPES, SUPPORTED_FLAT_MAP_FNS

Exported (execution):
  eval_expr(df, expr) -> pd.Series
  _apply_filter(df, where, tune, *, strict) -> pd.DataFrame
  _apply_flat_map(df, emit) -> pd.DataFrame
  _apply_reduce(df, group_by, measures) -> pd.DataFrame
  _apply_semi_join(left, right, on) -> pd.DataFrame
  _apply_anti_join(left, right, on) -> pd.DataFrame
  _align_union_input(df, col_map, schema_cols) -> pd.DataFrame
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from cadenza.common.logical import (
    Expr,
    ExprCall,
    ExprCol,
    ExprLit,
    ExprTune,
    FlatMapEmit,
    FlatMapEmitFrom,
    FlatMapEmitFn,
    JoinOn,
    Measure,
    TuneSpec,
)

logger = logging.getLogger(__name__)

_TUNABLE_RE = re.compile(r"\$\{(\w+)\}")


# ── Spec dataclasses ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MapFnSpec:
    """Metadata for one MAP ExprCall function."""
    name: str
    signature: str    # e.g. "(x)" or "(src, old, new)"
    description: str  # one-liner used in capability syntax_rules
    example: str      # JSON fragment used in capability valid_examples


@dataclass(frozen=True)
class FilterFnSpec:
    """Metadata for one FILTER single-function predicate."""
    name: str
    signature: str
    description: str


@dataclass(frozen=True)
class AggSpec:
    """Metadata for one REDUCE aggregation type."""
    name: str
    required_fields: List[str]  # fields beyond agg/output that are mandatory
    description: str


@dataclass(frozen=True)
class FlatMapFnSpec:
    """Metadata for one FLAT_MAP emit function."""
    name: str
    description: str


# ── Spec dicts — add a new entry here to extend engine support ─────────────────

_MAP_FN_SPECS: Dict[str, MapFnSpec] = {
    "lower":         MapFnSpec("lower",         "(x)",              "convert to lowercase",         '{"fn":"lower","args":["text"]}'),
    "upper":         MapFnSpec("upper",         "(x)",              "convert to uppercase",         '{"fn":"upper","args":["text"]}'),
    "strip":         MapFnSpec("strip",         "(x)",              "trim whitespace",              '{"fn":"strip","args":["text"]}'),
    "len":           MapFnSpec("len",           "(x)",              "string length (int)",          '{"fn":"len","args":["text"]}'),
    "concat":        MapFnSpec("concat",        "(args..., sep)",   "join strings with separator",  '{"fn":"concat","args":["first","last"],"sep":" "}'),
    "replace":       MapFnSpec("replace",       "(src, old, new)",  "literal string replace",       '{"fn":"replace","args":["text",{"lit":"foo"},{"lit":"bar"}]}'),
    "contains":      MapFnSpec("contains",      "(src, sub)",       "substring check (bool)",       '{"fn":"contains","args":["text",{"lit":"spam"}]}'),
    "regex_match":   MapFnSpec("regex_match",   "(src, pat)",       "regex match (bool)",           '{"fn":"regex_match","args":["text",{"lit":"^foo"}]}'),
    "regex_extract": MapFnSpec("regex_extract", "(src, pat)",       "first capture group",          '{"fn":"regex_extract","args":["text",{"lit":"(\\\\w+)"}]}'),
    "regex_replace": MapFnSpec("regex_replace", "(src, pat, repl)", "regex substitution",           '{"fn":"regex_replace","args":["text",{"lit":"\\\\s+"},{"lit":"_"}]}'),
    "coalesce":      MapFnSpec("coalesce",      "(a, b, ...)",      "first non-null value",         '{"fn":"coalesce","args":["col_a","col_b"]}'),
    "to_int":        MapFnSpec("to_int",        "(x)",              "cast to integer",              '{"fn":"to_int","args":["score"]}'),
    "to_float":      MapFnSpec("to_float",      "(x)",              "cast to float",                '{"fn":"to_float","args":["score"]}'),
    "to_str":        MapFnSpec("to_str",        "(x)",              "cast to string (NaN → '')",    '{"fn":"to_str","args":["score"]}'),
    "split_regex":   MapFnSpec("split_regex",   "(col, pat)",       "split string → list column",   '{"fn":"split_regex","args":["text",{"lit":"\\\\s+"}]}'),
    "if_else":       MapFnSpec("if_else",       "(cond, then, else)","conditional value",           '{"fn":"if_else","args":["is_valid",{"lit":"yes"},{"lit":"no"}]}'),
    "round":         MapFnSpec("round",         "(x, n)",           "round to n decimal places",    '{"fn":"round","args":["score",{"lit":2}]}'),
    "abs":           MapFnSpec("abs",           "(x)",              "absolute value",               '{"fn":"abs","args":["delta"]}'),
    "slice":         MapFnSpec("slice",         "(x, start, end)",  "substring by character index", '{"fn":"slice","args":["text",{"lit":0},{"lit":100}]}'),
}

_FILTER_FN_SPECS: Dict[str, FilterFnSpec] = {
    "contains":     FilterFnSpec("contains",     "(col, 'pat')", "substring match"),
    "icontains":    FilterFnSpec("icontains",    "(col, 'pat')", "case-insensitive substring"),
    "not_contains": FilterFnSpec("not_contains", "(col, 'pat')", "substring exclusion"),
    "startswith":   FilterFnSpec("startswith",   "(col, 'pre')", "prefix match"),
    "endswith":     FilterFnSpec("endswith",     "(col, 'suf')", "suffix match"),
    "regex_match":  FilterFnSpec("regex_match",  "(col, 'pat')", "regex match"),
    "is_null":      FilterFnSpec("is_null",      "(col)",        "null check"),
    "not_null":     FilterFnSpec("not_null",     "(col)",        "non-null check"),
    "isin":         FilterFnSpec("isin",         "(col, [...])", "membership test"),
    "not_isin":     FilterFnSpec("not_isin",     "(col, [...])", "membership exclusion"),
}

_AGG_SPECS: Dict[str, AggSpec] = {
    "COUNT":            AggSpec("COUNT",            [],                                 "row count per group"),
    "SUM":              AggSpec("SUM",              [],                                 "sum of values"),
    "AVG":              AggSpec("AVG",              [],                                 "mean of values"),
    "MIN":              AggSpec("MIN",              [],                                 "minimum value"),
    "MAX":              AggSpec("MAX",              [],                                 "maximum value"),
    "COLLECT":          AggSpec("COLLECT",          [],                                 "list of values per group"),
    "COLLECT_DISTINCT": AggSpec("COLLECT_DISTINCT", [],                                 "deduplicated list per group"),
    "PICK_BEST":        AggSpec("PICK_BEST",        ["score", "take", "output_prefix"], "row with max score per group"),
    "FIRST":            AggSpec("FIRST",            [],                                 "first value in group (DataFrame order)"),
    "LAST":             AggSpec("LAST",             [],                                 "last value in group (DataFrame order)"),
    "JOIN_STR":         AggSpec("JOIN_STR",         ["sep"],                            "join strings per group with separator"),
}

_FLAT_MAP_FN_SPECS: Dict[str, FlatMapFnSpec] = {
    "split_regex": FlatMapFnSpec("split_regex", "split string by regex into one row per token"),
    "split_fixed": FlatMapFnSpec("split_fixed", "split string into fixed-size chunks (args: col, chunk_size, overlap=0)"),
}

# ── SUPPORTED_* frozensets — auto-derived, never hand-edited ──────────────────

SUPPORTED_MAP_FNS      = frozenset(_MAP_FN_SPECS)
SUPPORTED_FILTER_FNS   = frozenset(_FILTER_FN_SPECS)
SUPPORTED_AGG_TYPES    = frozenset(_AGG_SPECS)
SUPPORTED_FLAT_MAP_FNS = frozenset(_FLAT_MAP_FN_SPECS)


# ── Expr coercion ─────────────────────────────────────────────────────────────

def _coerce(val: Any) -> Any:
    """Convert raw dict (from JSON) to ExprLit/ExprCol/ExprTune/ExprCall if applicable."""
    if isinstance(val, dict):
        if "col" in val and len(val) == 1:
            return ExprCol(col=val["col"])
        if "tune" in val and len(val) == 1:
            return ExprTune(tune=val["tune"])
        if "lit" in val and len(val) == 1:
            return ExprLit(lit=val["lit"])
        if "fn" in val:
            known = {k: v for k, v in val.items() if k in {"fn", "args", "sep", "pattern", "to"}}
            return ExprCall(**known)
    return val


def _get_sep(sep: Any) -> str:
    if sep is None:
        return ""
    if isinstance(sep, ExprLit):
        return str(sep.lit)
    if isinstance(sep, dict) and "lit" in sep:
        return str(sep["lit"])
    return str(sep)


def _resolve_arg(df: pd.DataFrame, arg: Any, tune: dict | None = None) -> pd.Series:
    """Resolve one ExprCall argument to a pd.Series aligned to df's index."""
    arg = _coerce(arg)
    if isinstance(arg, (ExprLit, ExprCol, ExprTune, ExprCall)):
        return eval_expr(df, arg, tune=tune)
    if isinstance(arg, str):
        # Legacy: string = implicit column ref if column exists, else literal.
        # New code should use ExprCol for column refs.
        return df[arg] if arg in df.columns else pd.Series([arg] * len(df), index=df.index)
    if isinstance(arg, list):
        return pd.Series([arg] * len(df), index=df.index)
    return pd.Series([arg] * len(df), index=df.index)


# ── eval_expr ─────────────────────────────────────────────────────────────────

def eval_expr(df: pd.DataFrame, expr: Expr, *, tune: dict | None = None) -> pd.Series:
    """Evaluate an Expr, returning a pd.Series aligned to df's index.

    Args:
        df:   DataFrame providing column context.
        expr: Expression to evaluate.
        tune: Optional dict of TuneSpec name → resolved float value,
              used to resolve ExprTune references.
    """
    expr = _coerce(expr)

    if isinstance(expr, ExprCol):
        if expr.col not in df.columns:
            raise KeyError(f"[eval_expr] Column {expr.col!r} not found. Available: {list(df.columns)}")
        return df[expr.col]

    if isinstance(expr, ExprTune):
        if tune is None or expr.tune not in tune:
            raise KeyError(f"[eval_expr] Tune variable {expr.tune!r} not found in tune dict.")
        val = tune[expr.tune]
        if isinstance(val, TuneSpec):
            val = val.effective()
        return pd.Series([float(val)] * len(df), index=df.index)

    if isinstance(expr, ExprLit):
        return pd.Series([expr.lit] * len(df), index=df.index)

    if isinstance(expr, str):
        # Legacy: implicit column ref if column exists, else literal.
        return df[expr] if expr in df.columns else pd.Series([expr] * len(df), index=df.index)

    if isinstance(expr, (int, float, bool)) or expr is None:
        return pd.Series([expr] * len(df), index=df.index)

    if isinstance(expr, list):
        return pd.Series([expr] * len(df), index=df.index)

    if isinstance(expr, ExprCall):
        fn = expr.fn
        args = [_resolve_arg(df, a, tune=tune) for a in expr.args]

        # ── Comparison operators ──
        if fn == "eq":
            return (args[0] == args[1])
        if fn == "ne":
            return (args[0] != args[1])
        if fn == "gt":
            return (args[0] > args[1])
        if fn == "ge":
            return (args[0] >= args[1])
        if fn == "lt":
            return (args[0] < args[1])
        if fn == "le":
            return (args[0] <= args[1])

        # ── Logical operators ──
        if fn == "and":
            return (args[0].astype(bool) & args[1].astype(bool))
        if fn == "or":
            return (args[0].astype(bool) | args[1].astype(bool))
        if fn == "not":
            return ~(args[0].astype(bool))

        # ── Filter-style functions ──
        if fn == "icontains":
            sub = str(args[1].iloc[0]) if len(args) > 1 else ""
            return args[0].astype(str).str.contains(sub, case=False, regex=False)
        if fn == "not_contains":
            sub = str(args[1].iloc[0]) if len(args) > 1 else ""
            return ~args[0].astype(str).str.contains(sub, regex=False)
        if fn == "startswith":
            pre = str(args[1].iloc[0]) if len(args) > 1 else ""
            return args[0].astype(str).str.startswith(pre)
        if fn == "endswith":
            suf = str(args[1].iloc[0]) if len(args) > 1 else ""
            return args[0].astype(str).str.endswith(suf)
        if fn == "is_null":
            return args[0].isna()
        if fn == "not_null":
            return args[0].notna()
        if fn == "isin":
            vals = args[1].iloc[0] if len(args) > 1 else []
            if not isinstance(vals, (list, set, frozenset)):
                vals = [vals]
            return args[0].isin(vals)
        if fn == "not_isin":
            vals = args[1].iloc[0] if len(args) > 1 else []
            if not isinstance(vals, (list, set, frozenset)):
                vals = [vals]
            return ~args[0].isin(vals)

        if fn == "concat":
            sep = _get_sep(expr.sep)
            if not args:
                return pd.Series([""] * len(df), index=df.index)
            return args[0].astype(str).str.cat(
                [a.astype(str) for a in args[1:]], sep=sep
            )
        if fn == "lower":
            return args[0].astype(str).str.lower()
        if fn == "upper":
            return args[0].astype(str).str.upper()
        if fn == "strip":
            return args[0].astype(str).str.strip()
        if fn == "len":
            return args[0].astype(str).str.len()
        if fn == "replace":
            old = str(args[1].iloc[0]) if len(args) > 1 else ""
            new = str(args[2].iloc[0]) if len(args) > 2 else ""
            return args[0].astype(str).str.replace(old, new, regex=False)
        if fn == "contains":
            sub = str(args[1].iloc[0]) if len(args) > 1 else ""
            return args[0].astype(str).str.contains(sub, regex=False)
        if fn == "regex_match":
            pat = str(args[1].iloc[0]) if len(args) > 1 else ""
            return args[0].astype(str).str.match(pat)
        if fn == "regex_extract":
            pat = expr.pattern or (str(args[1].iloc[0]) if len(args) > 1 else "")
            return args[0].astype(str).str.extract(pat, expand=False)
        if fn == "regex_replace":
            pat = str(args[1].iloc[0]) if len(args) > 1 else ""
            repl = str(args[2].iloc[0]) if len(args) > 2 else ""
            return args[0].astype(str).str.replace(pat, repl, regex=True)
        if fn == "coalesce":
            result = args[0].copy()
            for a in args[1:]:
                result = result.where(result.notna(), other=a)
            return result
        if fn == "to_int":
            return pd.to_numeric(args[0], errors="coerce").astype("Int64")
        if fn == "to_float":
            return pd.to_numeric(args[0], errors="coerce")
        if fn == "split_regex":
            # split_regex(col, pattern) — used in MAP context; returns list column
            pat = str(args[1].iloc[0]) if len(args) > 1 else r"\s+"
            return args[0].astype(str).str.split(pat)

        if fn == "to_str":
            return args[0].fillna("").astype(str).where(args[0].notna(), other="")

        if fn == "if_else":
            cond = args[0].astype(bool)
            then = args[1] if len(args) > 1 else pd.Series([None] * len(df), index=df.index)
            else_ = args[2] if len(args) > 2 else pd.Series([None] * len(df), index=df.index)
            return then.where(cond, other=else_)

        if fn == "round":
            n = int(args[1].iloc[0]) if len(args) > 1 else 0
            return pd.to_numeric(args[0], errors="coerce").round(n)

        if fn == "abs":
            return pd.to_numeric(args[0], errors="coerce").abs()

        if fn == "slice":
            start = int(args[1].iloc[0]) if len(args) > 1 else 0
            end = int(args[2].iloc[0]) if len(args) > 2 else None
            return args[0].astype(str).str[start:end]

        raise ValueError(f"[eval_expr] Unknown fn: {fn!r}")

    raise TypeError(f"[eval_expr] Cannot evaluate expr of type {type(expr)}")


# ── FILTER ────────────────────────────────────────────────────────────────────

def _substitute_tunables(where: str, tune: Dict[str, TuneSpec]) -> str:
    def replacer(m: re.Match) -> str:
        key = m.group(1)
        if key not in tune:
            raise ValueError(f"Undefined tunable ${{{key}}} in where={where!r}")
        return repr(tune[key].effective())
    return _TUNABLE_RE.sub(replacer, where)


# Simple patterns: fn_name(col, arg)
_WHERE_FN_RE = re.compile(r"^(\w+)\s*\((.+)\)$", re.DOTALL)


def _try_where_fn(df: pd.DataFrame, where: str) -> pd.Series | None:
    """Attempt to parse a single top-level function call in a WHERE predicate."""
    m = _WHERE_FN_RE.match(where.strip())
    if not m:
        return None

    fn = m.group(1)
    raw = m.group(2).strip()

    def _col(name: str) -> pd.Series:
        name = name.strip().strip("'\"")
        return df[name].astype(str) if name in df.columns else pd.Series([name] * len(df), index=df.index)

    if fn in ("contains", "icontains", "not_contains", "startswith", "endswith", "regex_match"):
        parts = raw.split(",", 1)
        col_s = _col(parts[0])
        pat = parts[1].strip().strip("'\"") if len(parts) > 1 else ""
        if fn == "contains":
            return col_s.str.contains(pat, regex=False)
        if fn == "icontains":
            return col_s.str.lower().str.contains(pat.lower(), regex=False)
        if fn == "not_contains":
            return ~col_s.str.contains(pat, regex=False)
        if fn == "startswith":
            return col_s.str.startswith(pat)
        if fn == "endswith":
            return col_s.str.endswith(pat)
        if fn == "regex_match":
            return col_s.str.match(pat)

    if fn == "is_null":
        col_name = raw.strip().strip("'\"")
        return df[col_name].isna() if col_name in df.columns else pd.Series([True] * len(df), index=df.index)

    if fn == "not_null":
        col_name = raw.strip().strip("'\"")
        return df[col_name].notna() if col_name in df.columns else pd.Series([False] * len(df), index=df.index)

    if fn in ("isin", "not_isin"):
        # isin(col, ['a', 'b', ...]) / not_isin(col, ['a', 'b', ...])
        parts = raw.split(",", 1)
        col_name = parts[0].strip().strip("'\"")
        import json
        try:
            values = json.loads(parts[1].strip().replace("'", '"'))
        except Exception:
            values = []
        mask = df[col_name].isin(values) if col_name in df.columns else pd.Series([False] * len(df), index=df.index)
        return ~mask if fn == "not_isin" else mask

    return None


# Regex: match a single '=' that is NOT preceded or followed by another '=' or '!' or '<' or '>'
_SINGLE_EQ_RE = re.compile(r"(?<![=!<>])=(?!=)")

# Regex: match single- or double-quoted string literals (including escaped quotes)
_STRING_LIT_RE = re.compile(r"""('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")


def _normalize_eq(where: str) -> str:
    """Convert SQL-style single '=' to pandas-compatible '=='.

    Preserves string literals: ``label = 'a=b'`` becomes ``label == 'a=b'``
    (the ``=`` inside quotes is NOT converted).
    """
    # Split into alternating [non-string, string, non-string, string, ...]
    parts = _STRING_LIT_RE.split(where)
    for i in range(0, len(parts), 2):  # only transform non-string parts
        parts[i] = _SINGLE_EQ_RE.sub("==", parts[i])
    return "".join(parts)


def _apply_filter(
    df: pd.DataFrame,
    where: Any,
    tune: Dict[str, TuneSpec],
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Apply FILTER predicate. Supports both legacy string and expression tree.

    Legacy string: "score > 0.5", "contains(text, 'spam')", "label == 'CAT'"
    Expression tree: {"fn": "gt", "args": [{"col": "score"}, 0.5]}
    """
    from cadenza.execution.result import ExecutionError
    try:
        # Expression tree path (new)
        if isinstance(where, (dict, ExprCall, ExprCol, ExprLit, ExprTune)):
            tune_vals = {k: v.effective() for k, v in tune.items()} if tune else {}
            mask = eval_expr(df, where, tune=tune_vals)
            return df.loc[mask.astype(bool)].reset_index(drop=True)

        # Legacy string path
        where_sub = _substitute_tunables(str(where), tune)
        where_sub = _normalize_eq(where_sub)
        mask = _try_where_fn(df, where_sub)
        if mask is None:
            mask = df.eval(where_sub)
        return df.loc[mask].reset_index(drop=True)
    except ExecutionError:
        raise
    except Exception as e:
        if strict:
            raise ExecutionError(f"FILTER failed: {where!r}", cause=e) from e
        logger.warning("[FILTER fail-closed] where=%r err=%r", where, e)
        return df.iloc[0:0].copy()


# ── FLAT_MAP ──────────────────────────────────────────────────────────────────

def _apply_flat_map(df: pd.DataFrame, emit: FlatMapEmit) -> pd.DataFrame:
    """Expand rows via FlatMapEmit spec (inline FLAT_MAP nodes only)."""
    if isinstance(emit, FlatMapEmitFrom):
        if emit.from_ not in df.columns:
            from cadenza.execution.result import ExecutionError
            raise ExecutionError(f"FLAT_MAP: column {emit.from_!r} not found")
        if emit.as_ == emit.from_:
            return df.explode(emit.as_).reset_index(drop=True)
        return df.explode(emit.from_).rename(columns={emit.from_: emit.as_}).reset_index(drop=True)

    if isinstance(emit, FlatMapEmitFn):
        if emit.fn == "split_regex":
            args = emit.args
            # args[0] = column name, args[1] = pattern (string or {"lit": ...})
            col_arg = args[0] if args else None
            pat_arg = args[1] if len(args) > 1 else r"\s+"

            if isinstance(col_arg, str) and col_arg in df.columns:
                source = df[col_arg].astype(str)
            else:
                source = df.iloc[:, 0].astype(str)

            if isinstance(pat_arg, dict) and "lit" in pat_arg:
                pat = str(pat_arg["lit"])
            elif isinstance(pat_arg, ExprLit):
                pat = str(pat_arg.lit)
            else:
                pat = str(pat_arg) if pat_arg is not None else r"\s+"

            lists = source.apply(lambda x: re.split(pat, x))
            return df.assign(**{emit.as_: lists}).explode(emit.as_).reset_index(drop=True)

        if emit.fn == "split_fixed":
            args = emit.args
            col_arg = args[0] if args else None
            size_arg = args[1] if len(args) > 1 else {"lit": 512}
            overlap_arg = args[2] if len(args) > 2 else {"lit": 0}

            if isinstance(col_arg, str) and col_arg in df.columns:
                source = df[col_arg].fillna("").astype(str)
            else:
                source = df.iloc[:, 0].fillna("").astype(str)

            def _get_int(v: Any) -> int:
                if isinstance(v, dict) and "lit" in v:
                    return int(v["lit"])
                if isinstance(v, ExprLit):
                    return int(v.lit)
                return int(v)

            size = _get_int(size_arg)
            overlap = _get_int(overlap_arg)
            step = max(1, size - overlap)

            def _chunk(text: str) -> list:
                return [text[i:i + size] for i in range(0, max(1, len(text)), step)
                        if text[i:i + size]]

            lists = source.apply(_chunk)
            return df.assign(**{emit.as_: lists}).explode(emit.as_).reset_index(drop=True)

        from cadenza.execution.result import ExecutionError
        raise ExecutionError(f"FLAT_MAP: unknown fn {emit.fn!r}")

    from cadenza.execution.result import ExecutionError
    raise ExecutionError(f"FLAT_MAP: unknown emit type {type(emit)}")


# ── REDUCE ────────────────────────────────────────────────────────────────────

def _agg_fn(agg: str):
    return {
        "COUNT": "count",
        "SUM": "sum",
        "AVG": "mean",
        "MIN": "min",
        "MAX": "max",
        "COLLECT": list,
        "COLLECT_DISTINCT": lambda x: list(dict.fromkeys(x)),
        "FIRST": lambda x: x.iloc[0] if len(x) > 0 else None,
        "LAST":  lambda x: x.iloc[-1] if len(x) > 0 else None,
    }[agg]


def _apply_reduce(
    df: pd.DataFrame,
    group_by: List[str],
    measures: List[Measure],
) -> pd.DataFrame:
    """GROUP BY + aggregate."""
    _special = {"PICK_BEST", "JOIN_STR"}
    regular = [m for m in measures if m.agg not in _special]
    pick_bests = [m for m in measures if m.agg == "PICK_BEST"]
    join_strs = [m for m in measures if m.agg == "JOIN_STR"]

    # ── Regular aggregations ──────────────────────────────────────────────────
    if regular:
        if group_by:
            agg_spec = {
                m.output: pd.NamedAgg(
                    column=m.input or df.columns[0],
                    aggfunc=_agg_fn(m.agg),
                )
                for m in regular
            }
            result = df.groupby(group_by, dropna=False).agg(**agg_spec).reset_index()
        else:
            row: Dict[str, Any] = {}
            for m in regular:
                col = m.input or df.columns[0]
                fn = _agg_fn(m.agg)
                row[m.output] = fn(df[col]) if callable(fn) else getattr(df[col], fn)()
            result = pd.DataFrame([row])
    else:
        if group_by:
            result = df[group_by].drop_duplicates().reset_index(drop=True)
        else:
            result = pd.DataFrame(index=[0])

    # ── JOIN_STR ──────────────────────────────────────────────────────────────
    for m in join_strs:
        sep = m.sep if m.sep is not None else " "
        col = m.input or df.columns[0]
        join_fn = lambda x, s=sep: s.join(x.fillna("").astype(str))
        if group_by:
            joined = df.groupby(group_by, dropna=False)[col].agg(join_fn).reset_index()
            joined = joined.rename(columns={col: m.output})
            result = result.merge(joined, on=group_by, how="left")
        else:
            result[m.output] = sep.join(df[col].fillna("").astype(str))

    # ── PICK_BEST ─────────────────────────────────────────────────────────────
    for m in pick_bests:
        if group_by:
            best_idx = df.groupby(group_by)[m.score].idxmax()
            best_df = df.loc[best_idx.values, group_by + m.take].copy()
            best_df = best_df.rename(columns={c: f"{m.output_prefix}{c}" for c in m.take})
            best_df = best_df.reset_index(drop=True)
            result = result.merge(best_df, on=group_by, how="left")
        else:
            best_idx = df[m.score].idxmax()
            for c in m.take:
                result[f"{m.output_prefix}{c}"] = df.loc[best_idx, c]

    return result


# ── SEMI / ANTI JOIN ──────────────────────────────────────────────────────────

def _apply_semi_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: List[JoinOn],
) -> pd.DataFrame:
    """Return left rows that have a match in right. No right columns added."""
    right_keys = right[[c.right for c in on]].drop_duplicates()
    right_keys = right_keys.rename(columns={c.right: c.left for c in on})
    merged = left.merge(
        right_keys, on=[c.left for c in on], how="left", indicator=True
    )
    mask = (merged["_merge"] == "both").values
    return left.iloc[np.where(mask)[0]].reset_index(drop=True)


def _apply_anti_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    on: List[JoinOn],
) -> pd.DataFrame:
    """Return left rows that have NO match in right. No right columns added."""
    right_keys = right[[c.right for c in on]].drop_duplicates()
    right_keys = right_keys.rename(columns={c.right: c.left for c in on})
    merged = left.merge(
        right_keys, on=[c.left for c in on], how="left", indicator=True
    )
    mask = (merged["_merge"] == "left_only").values
    return left.iloc[np.where(mask)[0]].reset_index(drop=True)


# ── UNION alignment ───────────────────────────────────────────────────────────

def _align_union_input(
    df: pd.DataFrame,
    col_map: Dict[str, Any],
    schema_cols: List[str],
) -> pd.DataFrame:
    """Align one UNION input df to the unified schema using col_map."""
    rows: Dict[str, Any] = {}
    for col in schema_cols:
        src = col_map.get(col)
        if src is None:
            rows[col] = [None] * len(df)
        elif isinstance(src, str) and src in df.columns:
            rows[col] = df[src].values
        elif isinstance(src, dict) and "lit" in src:
            rows[col] = [src["lit"]] * len(df)
        else:
            rows[col] = [src] * len(df)
    return pd.DataFrame(rows, index=df.index)
