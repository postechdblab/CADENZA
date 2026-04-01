"""
common/logical.py
─────────────────────────────
Plan data structures (Logical + Physical unified).

Key design:
- Single Plan type — no separate LogicalPlan / PhysicalPlan classes.
  TuneSpec.value=None  → Logical (optimizer has not set a value yet)
  TuneSpec.value set   → Physical (ready to execute)
- `op` discriminates node type (no `kind` field).
- CatalogNode always has op="CATALOG".
- FilterNode uses `where` (predicate string).
- JoinOn uses `cmp` (not `op`, avoids naming clash).
- bind / op_params / tune replace bindings / const_params / tunable_param_values.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Union, Annotated

from pydantic import BaseModel, Field, ConfigDict, model_validator


# ── Expr (for MAP inline expressions) ────────────────────────────────────────

class ExprLit(BaseModel):
    """Explicit literal. Use to avoid ambiguity: {'lit': 'hello'} is a string literal,
    whereas a bare string like 'text' means the column named 'text'."""
    model_config = ConfigDict(extra="forbid")
    lit: Any


class ExprCol(BaseModel):
    """Explicit column reference: {'col': 'column_name'}.

    In the new expression system, plain strings are always literals.
    Column references must use ExprCol."""
    model_config = ConfigDict(extra="forbid")
    col: str


class ExprTune(BaseModel):
    """Reference to a TuneSpec variable: {'tune': 'var_name'}.

    Resolved at execution time from the node's tune dict."""
    model_config = ConfigDict(extra="forbid")
    tune: str


class ExprCall(BaseModel):
    """Function call expression."""
    model_config = ConfigDict(extra="forbid")
    fn: str
    args: List[Any] = Field(default_factory=list)
    sep: Optional[Union[str, ExprLit]] = None
    pattern: Optional[str] = None
    to: Optional[str] = None


# str = column reference (legacy) or literal (new), int/float/bool/None = scalar literals
Expr = Union[str, int, float, bool, None, ExprLit, ExprCol, ExprTune, ExprCall]


# ── TuneSpec ─────────────────────────────────────────────────────────────────

class TuneSpec(BaseModel):
    """One BO-tunable parameter.

    Logical plan  : value=None  (optimizer has not assigned a value yet)
    Physical plan : value is set (optimizer filled it in)

    effective() always returns a concrete float.
    """
    model_config = ConfigDict(extra="forbid")
    default: float
    range: Tuple[float, float]
    value: Optional[float] = None
    param_type: Literal["float", "int"] = "float"
    step: int = 1  # only used when param_type == "int"

    def effective(self) -> float:
        return self.value if self.value is not None else self.default


# ── Join / Sort / Measure helpers ─────────────────────────────────────────────

class JoinOn(BaseModel):
    """Join condition: left_col <cmp> right_col."""
    model_config = ConfigDict(extra="forbid")
    left: str
    right: str
    cmp: Literal["==", "!=", ">", "<", ">=", "<="] = "=="


class SortBy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    order: Literal["ASC", "DESC"] = "ASC"


class Measure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agg: Literal[
        "COUNT", "SUM", "AVG", "MIN", "MAX",
        "COLLECT", "COLLECT_DISTINCT", "PICK_BEST",
        "FIRST", "LAST", "JOIN_STR",
    ]
    input: Optional[str] = None
    output: Optional[str] = None
    # PICK_BEST only
    score: Optional[str] = None
    take: Optional[List[str]] = None
    output_prefix: Optional[str] = None
    # JOIN_STR only
    sep: Optional[str] = None

    @model_validator(mode="after")
    def _check(self) -> "Measure":
        if self.agg == "PICK_BEST":
            if not (self.score and self.take and self.output_prefix):
                raise ValueError("PICK_BEST requires: score, take, output_prefix")
        else:
            if not self.output:
                raise ValueError(f"{self.agg} requires: output")
        return self


# ── FlatMap emit spec ─────────────────────────────────────────────────────────

class FlatMapEmitFrom(BaseModel):
    """Explode an existing list column."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    kind: Literal["from"] = "from"
    as_: str = Field(..., alias="as")
    from_: str = Field(..., alias="from")


class FlatMapEmitFn(BaseModel):
    """Explode via a built-in function (e.g. split_regex)."""
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    kind: Literal["fn"] = "fn"
    as_: str = Field(..., alias="as")
    fn: str
    args: List[Any] = Field(default_factory=list)


FlatMapEmit = Annotated[
    Union[FlatMapEmitFrom, FlatMapEmitFn],
    Field(discriminator="kind"),
]


# ── Node base ─────────────────────────────────────────────────────────────────

class NodeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    id: str
    op: str


# ── Inline node types ─────────────────────────────────────────────────────────

class ScanNode(NodeBase):
    op: Literal["SCAN"] = "SCAN"
    table: str


class ProjectNode(NodeBase):
    op: Literal["PROJECT"] = "PROJECT"
    input: str
    keep: List[str]
    rename: Optional[Dict[str, str]] = None


class FilterNode(NodeBase):
    op: Literal["FILTER"] = "FILTER"
    input: str
    where: Any  # str (legacy pandas eval) or expression tree (dict/ExprCall)
    tune: Dict[str, TuneSpec] = Field(default_factory=dict)


class MapNode(NodeBase):
    op: Literal["MAP"] = "MAP"
    input: str
    adds: Dict[str, Any]     # values are Expr (validated at execution time)


class FlatMapNode(NodeBase):
    op: Literal["FLAT_MAP"] = "FLAT_MAP"
    input: str
    parent_key: Optional[str] = None
    emit: FlatMapEmit


class JoinNode(NodeBase):
    op: Literal["JOIN"] = "JOIN"
    left: str
    right: str
    how: Literal["INNER", "LEFT", "RIGHT", "FULL"] = "INNER"
    on: List[JoinOn]
    suffixes: Optional[Dict[str, str]] = None


class SemiJoinNode(NodeBase):
    op: Literal["SEMI_JOIN"] = "SEMI_JOIN"
    left: str
    right: str
    on: List[JoinOn]


class AntiJoinNode(NodeBase):
    op: Literal["ANTI_JOIN"] = "ANTI_JOIN"
    left: str
    right: str
    on: List[JoinOn]


class ReduceNode(NodeBase):
    op: Literal["REDUCE"] = "REDUCE"
    input: str
    group_by: List[str]
    measures: List[Measure]


class DistinctNode(NodeBase):
    op: Literal["DISTINCT"] = "DISTINCT"
    input: str
    subset: Optional[List[str]] = None


class SortNode(NodeBase):
    op: Literal["SORT"] = "SORT"
    input: str
    by: List[SortBy]


class TopKNode(NodeBase):
    op: Literal["TOPK"] = "TOPK"
    input: str
    by: List[SortBy]
    k: int


class LimitNode(NodeBase):
    op: Literal["LIMIT"] = "LIMIT"
    input: str
    n: int


class UnionNode(NodeBase):
    op: Literal["UNION"] = "UNION"
    inputs: List[str] = Field(..., min_length=2)
    schema_cols: List[str] = Field(..., alias="schema")
    align: Dict[str, Dict[str, Any]]
    all: bool = False


# ── Catalog node ──────────────────────────────────────────────────────────────

class CatalogNode(NodeBase):
    """Dispatches to a registered PhysicalOperator via the catalog.

    params      : {slot → expression} — unified bindings + operator params.
                  Values are expressions: {"col": "X"} for column refs,
                  {"fn": ...} for function calls, literals for constants.
    tune        : BO-tunable parameters   (how to optimize the operator)
    output_prefix: prefix applied to new columns produced by the operator

    Legacy fields (bind, op_params) are still accepted for backward compatibility
    but will be removed. If params is provided, bind/op_params are ignored.
    """
    op: Literal["CATALOG"] = "CATALOG"
    name: str
    input: str
    params: Dict[str, Any] = Field(default_factory=dict)
    # Legacy fields — kept for backward compat during migration
    bind: Dict[str, str] = Field(default_factory=dict, exclude=True)
    op_params: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    tune: Dict[str, TuneSpec] = Field(default_factory=dict)
    output_prefix: Optional[str] = None

    def resolved_params(self) -> Dict[str, Any]:
        """Return unified params, merging legacy bind/op_params if needed."""
        if self.params:
            return self.params
        # Legacy: convert bind to {"col": "X"} + merge op_params as literals
        merged: Dict[str, Any] = {}
        for slot, col in self.bind.items():
            merged[slot] = {"col": col}
        merged.update(self.op_params)
        return merged


# ── Node union (discriminated by `op`) ────────────────────────────────────────

Node = Annotated[
    Union[
        ScanNode, ProjectNode, FilterNode, MapNode, FlatMapNode,
        JoinNode, SemiJoinNode, AntiJoinNode,
        ReduceNode, DistinctNode, SortNode, TopKNode, LimitNode,
        UnionNode, CatalogNode,
    ],
    Field(discriminator="op"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def node_inputs(node: Any) -> List[str]:
    """Return the list of input node IDs for a node."""
    op = node.op
    if op == "SCAN":
        return []
    if op == "UNION":
        return list(node.inputs)
    if op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
        return [node.left, node.right]
    return [node.input]


def topo_levels(id_map: Dict[str, Any]) -> List[List[str]]:
    """Return node IDs grouped by dependency level.

    Level 0: nodes with no inputs (SCAN).
    Level k: nodes whose inputs are all in levels < k.
    Nodes within the same level have no mutual dependencies.
    """
    depth: Dict[str, int] = {}

    def _depth(nid: str) -> int:
        if nid in depth:
            return depth[nid]
        node = id_map[nid]
        parents = node_inputs(node)
        d = 0 if not parents else max(_depth(p) for p in parents if p in id_map) + 1
        depth[nid] = d
        return d

    for nid in id_map:
        _depth(nid)

    max_d = max(depth.values(), default=-1)
    levels: List[List[str]] = [[] for _ in range(max_d + 1)]
    for nid, d in depth.items():
        levels[d].append(nid)
    return levels


def topo_order(id_map: Dict[str, Any]) -> List[str]:
    """Kahn's algorithm. Returns node IDs in topological order.
    Raises ValueError on cycle."""
    # Build forward edges: src → [dst, ...]
    edges: Dict[str, List[str]] = {nid: [] for nid in id_map}
    in_deg: Dict[str, int] = {nid: 0 for nid in id_map}

    for nid, node in id_map.items():
        for src in node_inputs(node):
            if src in edges:
                edges[src].append(nid)
                in_deg[nid] += 1

    queue = [nid for nid, d in in_deg.items() if d == 0]
    result: List[str] = []
    while queue:
        cur = queue.pop()
        result.append(cur)
        for nxt in edges.get(cur, []):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)

    if len(result) != len(id_map):
        raise ValueError("Cycle detected in plan (topological sort incomplete).")
    return result


# ── Plan ──────────────────────────────────────────────────────────────────────

class Plan(BaseModel):
    """Unified Logical / Physical plan.

    is_physical() → True when every TuneSpec has a value assigned.
    """
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    version: Literal["cadenza_plan_v1"] = "cadenza_plan_v1"
    nodes: List[Node]
    output: str

    @model_validator(mode="after")
    def _validate(self) -> "Plan":
        id_map = self.to_id_map()
        # unique IDs
        if len(id_map) != len(self.nodes):
            raise ValueError("Duplicate node IDs in plan.")
        # output exists
        if self.output not in id_map:
            raise ValueError(f"output node '{self.output}' not found in plan.")
        # all input references exist
        for node in self.nodes:
            for inp in node_inputs(node):
                if inp not in id_map:
                    raise ValueError(
                        f"Node '{node.id}' references unknown input '{inp}'."
                    )
        return self

    def to_id_map(self) -> Dict[str, Any]:
        return {n.id: n for n in self.nodes}

    def is_physical(self) -> bool:
        """True iff every TuneSpec in the plan has a concrete value."""
        for node in self.nodes:
            for spec in getattr(node, "tune", {}).values():
                if spec.value is None:
                    return False
        return True

    def topo(self) -> List[str]:
        return topo_order(self.to_id_map())

    def to_json(self) -> str:
        return self.model_dump_json(indent=2, by_alias=True, exclude_none=True)

    @classmethod
    def from_json(cls, s: str) -> "Plan":
        return cls.model_validate_json(s)
