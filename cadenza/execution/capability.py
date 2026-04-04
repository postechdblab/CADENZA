"""
execution/capability.py
─────────────────────────────────────
EngineCapabilitySpec — machine-readable declarations of what each node type supports.

syntax_rules and valid_examples for function-heavy nodes (FILTER, MAP, FLAT_MAP,
REDUCE) are auto-generated from the spec dicts in exprs.py. Adding a function to
exprs.py automatically updates the capability text — no manual edit needed here.

Exported:
    NodeCapability       — per-op description + rules + examples + validator_fn
    EngineCapabilitySpec — full set; query with .get(op) or .as_dict()
    ENGINE_CAPABILITY    — singleton covering all 15 supported node types
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from cadenza.execution.exprs import (
    _AGG_SPECS,
    _FILTER_FN_SPECS,
    _FLAT_MAP_FN_SPECS,
    _MAP_FN_SPECS,
)
from cadenza.execution.validate import (
    validate_agg_type,
    validate_filter_predicate,
    validate_flat_map_emit_fn,
    validate_map_fn,
)


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class NodeCapability:
    """Describes what one node type supports.

    validator_fn is always imported from validate.py — never a hand-written lambda.
    syntax_rules / valid_examples for function nodes are auto-generated from
    the spec dicts in exprs.py.
    """
    op: str
    description: str
    syntax_rules: List[str]
    valid_examples: List[str]
    invalid_examples: List[str]
    validator_fn: Optional[Callable] = None


@dataclass
class EngineCapabilitySpec:
    """Complete capability declarations for all supported node types."""
    nodes: List[NodeCapability] = field(default_factory=list)

    def get(self, op: str) -> Optional[NodeCapability]:
        for n in self.nodes:
            if n.op == op:
                return n
        return None

    def as_dict(self) -> Dict[str, NodeCapability]:
        return {n.op: n for n in self.nodes}

    def supported_ops(self) -> List[str]:
        return sorted(n.op for n in self.nodes)


# ── Helpers for auto-generated text ──────────────────────────────────────────

def _filter_fn_list() -> str:
    """Auto-generate the supported FILTER function list from _FILTER_FN_SPECS."""
    return ", ".join(
        f"{s.name}{s.signature}"
        for s in _FILTER_FN_SPECS.values()
    )

def _map_fn_list() -> str:
    """Auto-generate the supported MAP function list from _MAP_FN_SPECS."""
    return ", ".join(
        f"{s.name}{s.signature}"
        for s in _MAP_FN_SPECS.values()
    )

def _agg_type_list() -> str:
    """Auto-generate the supported agg type list from _AGG_SPECS."""
    return ", ".join(_AGG_SPECS)

def _flat_map_fn_list() -> str:
    """Auto-generate the supported FLAT_MAP fn list from _FLAT_MAP_FN_SPECS."""
    return ", ".join(_FLAT_MAP_FN_SPECS)


# ── Individual node capabilities ──────────────────────────────────────────────

_SCAN = NodeCapability(
    op="SCAN",
    description="Reads a named table from the input tables dict. No transformation.",
    syntax_rules=[
        "'table' (string) — name of the input table passed to engine.execute().",
        "SCAN produces all columns of the named table.",
        "Every plan must have at least one SCAN node.",
    ],
    valid_examples=[
        '{"op": "SCAN", "id": "n0", "table": "docs"}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_PROJECT = NodeCapability(
    op="PROJECT",
    description="Selects and optionally renames columns. All other columns are dropped.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'keep' (list of strings) — column names to retain.",
        "'rename' (dict, optional) — maps old_name → new_name.",
        "Every name in 'keep' must exist in the upstream schema.",
        "Renamed columns must be referenced by their NEW name in downstream nodes.",
    ],
    valid_examples=[
        '{"op": "PROJECT", "keep": ["id", "text"], "rename": {"id": "doc_id"}}',
        '{"op": "PROJECT", "keep": ["score"]}',
    ],
    invalid_examples=[
        '{"op": "PROJECT", "keep": ["missing_col"]}'
        '  -- INVALID: "missing_col" does not exist in the upstream schema.',
    ],
    validator_fn=None,
)

_FILTER = NodeCapability(
    op="FILTER",
    description="Keeps rows where the predicate evaluates to True.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'where' — an expression tree that evaluates to a boolean per row.",
        "Column references: {\"col\": \"column_name\"}.",
        "Comparisons: {\"fn\": \"gt\", \"args\": [{\"col\": \"score\"}, 0.5]} for score > 0.5.",
        "Equality: {\"fn\": \"eq\", \"args\": [{\"col\": \"label\"}, \"CAT\"]}.",
        "Boolean column: {\"fn\": \"eq\", \"args\": [{\"col\": \"relevant\"}, true]}.",
        "Logical: {\"fn\": \"and\", \"args\": [expr1, expr2]}, {\"fn\": \"or\"}, {\"fn\": \"not\"}.",
        f"String functions: {_filter_fn_list()}.",
        "Tunable threshold: use {\"tune\": \"t\"} with a 'tune' dict on the node.",
        "When filtering on a CATALOG output score (float), prefer {\"tune\": \"t\"} over a "
        "hardcoded number — the optimizer will find the best threshold from data.",
        "Supported comparison fns: eq, ne, gt, ge, lt, le.",
        "Supported string fns: contains, icontains, not_contains, startswith, endswith, "
        "regex_match, is_null, not_null, isin, not_isin.",
    ],
    valid_examples=[
        'where: {"fn": "gt", "args": [{"col": "score"}, {"tune": "t"}]}, tune: {"t": {"default": 0.5, "range": [0.0, 1.0]}}  -- tunable threshold',
        'where: {"fn": "eq", "args": [{"col": "label"}, "ENTAILMENT"]}  -- categorical',
        'where: {"fn": "eq", "args": [{"col": "relevant"}, true]}  -- boolean',
        'where: {"fn": "contains", "args": [{"col": "text"}, "spam"]}  -- substring',
        'where: {"fn": "isin", "args": [{"col": "label"}, ["pos", "neg"]]}  -- membership',
        'where: {"fn": "and", "args": [{"fn": "gt", "args": [{"col": "score"}, 0.5]}, {"fn": "eq", "args": [{"col": "label"}, "CAT"]}]}  -- combined',
    ],
    invalid_examples=[
        'where: "score > 0.5"  -- INVALID: use expression tree, not string.',
    ],
    validator_fn=validate_filter_predicate,
)

_MAP = NodeCapability(
    op="MAP",
    description=(
        "Adds new columns derived from existing columns. "
        "Existing columns are preserved unchanged."
    ),
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'adds' (dict) — maps new_column_name → expression.",
        "Column reference: {\"col\": \"column_name\"}.",
        "Literal: plain string, number, bool, null, or {\"lit\": value}.",
        "Function call: {\"fn\": \"name\", \"args\": [...]}.",
        f"Supported functions: {_map_fn_list()}.",
        "Args can be column refs ({\"col\": \"X\"}), literals, or nested fn calls.",
        "Nested: {'fn':'lower','args':[{'fn':'strip','args':[{'col':'text'}]}]}.",
        "UNSUPPORTED: arithmetic string expressions like 'score + 1' or 'a * b'.",
    ],
    valid_examples=[
        'adds: {"low": {"fn": "lower", "args": [{"col": "text"}]}}',
        'adds: {"full": {"fn": "concat", "args": [{"col": "first"}, " ", {"col": "last"}]}}',
        'adds: {"flag": {"fn": "contains", "args": [{"col": "text"}, "spam"]}}',
        'adds: {"map_output": {"col": "some_column"}}  -- copy column',
    ],
    invalid_examples=[
        'adds: {"scaled": "score * 0.5"}'
        "  -- INVALID: arithmetic string expression not supported."
        "  FIX: arithmetic is not currently supported in MAP.",
    ],
    validator_fn=validate_map_fn,
)

_FLAT_MAP = NodeCapability(
    op="FLAT_MAP",
    description="Expands one row into multiple rows via a list column or a split function.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'emit' is either a from-spec or a fn-spec.",
        "From-spec {'from': col, 'as': new_col}: explode a list-typed column.",
        "Fn-spec {'fn': name, 'args': [...], 'as': new_col}: apply split function.",
        # ← auto-generated from _FLAT_MAP_FN_SPECS
        f"Supported emit fn values: {_flat_map_fn_list()}.",
    ],
    valid_examples=[
        '{"op": "FLAT_MAP", "emit": {"from": "items", "as": "item"}}',
        r'{"op": "FLAT_MAP", "emit": {"fn": "split_regex", "args": ["text", {"lit": "\\s+"}], "as": "token"}}',
    ],
    invalid_examples=[
        '{"emit": {"fn": "unknown_fn", "as": "x"}}'
        "  -- INVALID: unknown_fn is not a supported emit fn.",
    ],
    validator_fn=validate_flat_map_emit_fn,
)

_JOIN = NodeCapability(
    op="JOIN",
    description=(
        "Merges two node outputs on matching key columns. "
        "Produces columns from both sides."
    ),
    syntax_rules=[
        "'left' and 'right' reference upstream node IDs.",
        "'on' is a list of {left: col, right: col} equi-join pairs.",
        "'how' controls join type: INNER (default), LEFT, RIGHT, FULL.",
        "Column name conflicts: left column wins; use 'suffixes' to disambiguate.",
        "UNSUPPORTED: non-equi joins (e.g., left.a > right.b).",
    ],
    valid_examples=[
        '{"op": "JOIN", "left": "l", "right": "r", "on": [{"left": "id", "right": "id"}]}',
        '{"op": "JOIN", "left": "l", "right": "r", "on": [{"left": "id", "right": "ref"}], "how": "LEFT"}',
    ],
    invalid_examples=[
        '{"on": [{"left": "a", "right": "b", "cmp": ">"}]}'
        "  -- INVALID: non-equi joins are not supported."
        "  FIX: precompute a comparison flag in MAP, then use FILTER or SEMI_JOIN.",
    ],
    validator_fn=None,
)

_SEMI_JOIN = NodeCapability(
    op="SEMI_JOIN",
    description=(
        "Returns left rows that have a match in right. "
        "Right columns are NOT added to the output."
    ),
    syntax_rules=[
        "Output schema = left input schema only (no right columns).",
        "'on' is a list of {left: col, right: col} equi-join conditions.",
    ],
    valid_examples=[
        '{"op": "SEMI_JOIN", "left": "l", "right": "r", "on": [{"left": "id", "right": "id"}]}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_ANTI_JOIN = NodeCapability(
    op="ANTI_JOIN",
    description=(
        "Returns left rows that have NO match in right. "
        "Right columns are NOT added to the output."
    ),
    syntax_rules=[
        "Output schema = left input schema only (no right columns).",
        "'on' is a list of {left: col, right: col} equi-join conditions.",
    ],
    valid_examples=[
        '{"op": "ANTI_JOIN", "left": "l", "right": "r", "on": [{"left": "id", "right": "id"}]}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_REDUCE = NodeCapability(
    op="REDUCE",
    description="Groups rows by key columns and computes aggregates.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'group_by' (list of strings) — key columns; may be empty for global aggregation.",
        "'measures' (list) — each measure specifies an aggregation.",
        # ← auto-generated from _AGG_SPECS
        f"Supported agg types: {_agg_type_list()}.",
        "Standard measures require: agg, input (source column), output (result column name).",
        f"PICK_BEST requires: {', '.join(_AGG_SPECS['PICK_BEST'].required_fields)}.",
    ],
    valid_examples=[
        '{"op": "REDUCE", "group_by": ["cat"], '
        '"measures": [{"agg": "COUNT", "input": "id", "output": "cnt"}]}',
        '{"op": "REDUCE", "group_by": ["cat"], '
        '"measures": [{"agg": "PICK_BEST", "score": "score", "take": ["text"], "output_prefix": "best_"}]}',
        '{"op": "REDUCE", "group_by": [], '
        '"measures": [{"agg": "SUM", "input": "score", "output": "total"}]}',
    ],
    invalid_examples=[
        '{"agg": "MEDIAN"}'
        "  -- INVALID: MEDIAN is not a supported aggregation type.",
    ],
    validator_fn=validate_agg_type,
)

_DISTINCT = NodeCapability(
    op="DISTINCT",
    description="Removes duplicate rows. Can deduplicate on a subset of columns.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'subset' (list of strings, optional) — columns to deduplicate on.",
        "If 'subset' is omitted or empty, all columns are used.",
    ],
    valid_examples=[
        '{"op": "DISTINCT", "subset": ["id"]}',
        '{"op": "DISTINCT"}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_SORT = NodeCapability(
    op="SORT",
    description="Sorts rows by one or more columns.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'by' is a list of {key: col, order: ASC|DESC} objects.",
        "SORT does not change the schema or row count.",
    ],
    valid_examples=[
        '{"op": "SORT", "by": [{"key": "score", "order": "DESC"}]}',
        '{"op": "SORT", "by": [{"key": "date", "order": "ASC"}, {"key": "score", "order": "DESC"}]}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_TOPK = NodeCapability(
    op="TOPK",
    description="Returns the top-k rows sorted by specified columns.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'by' is a list of {key, order} objects (same format as SORT).",
        "'k' (int) — maximum number of rows to return.",
        "TOPK does not change the schema.",
    ],
    valid_examples=[
        '{"op": "TOPK", "by": [{"key": "score", "order": "DESC"}], "k": 10}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_LIMIT = NodeCapability(
    op="LIMIT",
    description="Returns the first n rows in the current order.",
    syntax_rules=[
        "'input' (string) — node ID of the upstream data source.",
        "'n' (int) — maximum number of rows to return.",
        "LIMIT does not sort — use SORT or TOPK before LIMIT if order matters.",
    ],
    valid_examples=[
        '{"op": "LIMIT", "n": 100}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_UNION = NodeCapability(
    op="UNION",
    description="Combines multiple node outputs into one table with a unified schema.",
    syntax_rules=[
        "'inputs' (list of node IDs) — two or more upstream nodes to combine.",
        "'schema' (list of strings) — the output column names.",
        "'align' (dict) — maps each input node ID to its column mapping "
        "{output_col: source_col_or_literal}.",
        "Use {'lit': value} in align to provide a constant for a column.",
        "'all' (bool, default false) — if true, keep duplicate rows; if false, deduplicate.",
    ],
    valid_examples=[
        '{"op": "UNION", "inputs": ["s1", "s2"], "schema": ["score"], '
        '"align": {"s1": {"score": "score"}, "s2": {"score": "val"}}, "all": true}',
    ],
    invalid_examples=[],
    validator_fn=None,
)

_CATALOG = NodeCapability(
    op="CATALOG",
    description=(
        "Invokes a registered operator from the CadenzaCatalog. "
        "Adds operator output columns to the row."
    ),
    syntax_rules=[
        "'name' must match an operator registered in the catalog.",
        "'input' references the upstream node ID.",
        "'params' (dict) — operator parameters. Column refs use {\"col\": \"name\"}, literals are plain values.",
        "  Example: \"params\": {\"input\": {\"col\": \"text\"}, \"query\": \"find cats\", \"labels\": [\"A\",\"B\"]}",
        "'tune' (dict) — BO-tunable parameters as TuneSpec objects (how to optimize).",
        "'output_prefix' (string, optional) — prepended to all new output columns.",
        "MAP operators: output schema = input schema + operator output columns.",
        "FLAT_MAP operators: output may have more rows than input.",
    ],
    valid_examples=[
        '{"op": "CATALOG", "name": "OpTextCls", "input": "n0", '
        '"params": {"input": {"col": "text"}, "labels": ["pos", "neg"]}, '
        '"output_prefix": "cls_"}',
    ],
    invalid_examples=[
        '{"name": "UnknownOp"}'
        "  -- INVALID: operator not registered in catalog.",
        '{"params": {"input": {"col": "nonexistent_col"}}}'
        "  -- INVALID: source column does not exist in upstream schema.",
    ],
    validator_fn=None,
)


# ── Singleton instance ─────────────────────────────────────────────────────────

ENGINE_CAPABILITY = EngineCapabilitySpec(nodes=[
    _SCAN,
    _PROJECT,
    _FILTER,
    _MAP,
    _FLAT_MAP,
    _JOIN,
    _SEMI_JOIN,
    _ANTI_JOIN,
    _REDUCE,
    _DISTINCT,
    _SORT,
    _TOPK,
    _LIMIT,
    _UNION,
    _CATALOG,
])
