"""
execution/plan_validator.py
────────────────────────────────────────
PlanValidator — validates a Plan before execution.

Three stages, each using the corresponding engine API file:
  Stage 2 — column reference validation  (ColumnOracle)
  Stage 3 — catalog validation           (CadenzaCatalog.logical_ops)
  Stage 4 — capability validation        (ENGINE_CAPABILITY + validate.py)

Usable standalone (e.g. planner retry loop) or via engine._validate_plan().

Exported:
    ValidationError
    PlanValidator
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import ExprCall, FlatMapEmitFn, Plan
from cadenza.execution.capability import ENGINE_CAPABILITY, EngineCapabilitySpec
from cadenza.execution.oracle import ColumnOracle


# ── Helper: extract column references from FILTER where clause ────────────────

# Tunable placeholder regex
_TUNABLE_RE = re.compile(r"\$\{\w+\}")
# Matches fn(args) patterns
_FN_CALL_RE = re.compile(r"^(\w+)\s*\((.+)\)$", re.DOTALL)
# Identifiers in expressions (after removing strings and function calls)
_IDENT_RE = re.compile(r"\b([a-zA-Z_]\w*)\b")
# Keywords that should not be treated as column names
_KEYWORDS = frozenset({
    "and", "or", "not", "in", "is", "True", "False", "None",
    "true", "false", "null", "nan",
})


def _extract_expr_tree_columns(expr: Any) -> Set[str]:
    """Extract column names from an expression tree (dict/nested)."""
    if isinstance(expr, dict):
        if "col" in expr and len(expr) == 1:
            return {expr["col"]}
        if "fn" in expr:
            cols: Set[str] = set()
            for arg in expr.get("args", []):
                cols |= _extract_expr_tree_columns(arg)
            return cols
    return set()


def _extract_filter_columns(where: Any, available: Set[str]) -> Set[str]:
    """Best-effort extraction of column names referenced in a FILTER where clause.

    Supports both expression tree (dict) and legacy string format.
    """
    # Expression tree path
    if isinstance(where, dict):
        return _extract_expr_tree_columns(where)

    if not isinstance(where, str):
        return set()

    # Legacy string path
    # Remove tunable placeholders
    s = _TUNABLE_RE.sub("0", where)

    # Check if it's a function call like contains(col, 'value')
    fn_match = _FN_CALL_RE.match(s.strip())
    if fn_match:
        raw_args = fn_match.group(2)
        # First arg is typically the column name
        parts = raw_args.split(",", 1)
        col = parts[0].strip().strip("'\"")
        if _IDENT_RE.match(col) and col not in _KEYWORDS:
            return {col}
        return set()

    # Remove string literals to avoid matching words inside strings
    s = re.sub(r"'[^']*'", "", s)
    s = re.sub(r'"[^"]*"', "", s)

    # Extract identifiers that appear next to comparison operators
    # This catches patterns like: col == 'val', col > 5, col != x
    comp_cols = set(re.findall(r"\b([a-zA-Z_]\w*)\b\s*(?:[=!<>]=?|==)", s))
    comp_cols |= set(re.findall(r"(?:[=!<>]=?|==)\s*\b([a-zA-Z_]\w*)\b", s))
    comp_cols -= _KEYWORDS

    return comp_cols


# ── ValidationError ───────────────────────────────────────────────────────────

@dataclass
class ValidationError:
    stage: int                           # 2, 3, or 4
    node_id: str
    error_code: str                      # e.g. "MISSING_COLUMN", "UNKNOWN_OPERATOR"
    detail: str                          # human-readable description
    available_columns: List[str] = field(default_factory=list)  # stage 2 only
    fix_hint: str = ""                   # stage 4 only (from NodeCapability)


# ── PlanValidator ─────────────────────────────────────────────────────────────

class PlanValidator:
    """Validates a Plan across three stages before it is executed.

    Args:
        catalog    : CadenzaCatalog — used for stages 2 (schema) and 3 (catalog).
        capability : EngineCapabilitySpec — used for stage 4. Defaults to
                     ENGINE_CAPABILITY (the singleton for the live engine).
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        capability: EngineCapabilitySpec = ENGINE_CAPABILITY,
    ) -> None:
        self.catalog = catalog
        self.capability = capability

    def validate(
        self,
        plan: Plan,
        table_schemas: Dict[str, List[str]],
    ) -> List[ValidationError]:
        """Run all stages. Returns [] if the plan is valid."""
        errors: List[ValidationError] = []
        errors += self._stage2_columns(plan, table_schemas)
        errors += self._stage3_catalog(plan)
        errors += self._stage4_capability(plan)
        return errors

    # ── Stage 2: Column reference validation ──────────────────────────────────

    def _stage2_columns(
        self,
        plan: Plan,
        table_schemas: Dict[str, List[str]],
    ) -> List[ValidationError]:
        oracle = ColumnOracle(plan, table_schemas, self.catalog)
        errors: List[ValidationError] = []
        id_map = plan.to_id_map()

        for node_id in plan.topo():
            node = id_map[node_id]
            op = node.op
            before = oracle.columns_before(node_id)
            before_set = set(before)

            def _col_err(col: str, available: List[str]) -> ValidationError:
                return ValidationError(
                    stage=2,
                    node_id=node_id,
                    error_code="MISSING_COLUMN",
                    detail=f"Column {col!r} not found. "
                           f"Available: {sorted(available)}",
                    available_columns=sorted(available),
                )

            if op == "FILTER":
                # Best-effort column reference check for where clause
                filter_cols = _extract_filter_columns(node.where, before_set)
                for col in filter_cols:
                    if col not in before_set:
                        errors.append(_col_err(col, before))

            elif op == "PROJECT":
                for col in node.keep:
                    if col not in before_set:
                        errors.append(_col_err(col, before))

            elif op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
                left_set = set(oracle.columns_before(node_id))
                right_set = set(oracle.right_columns_before(node_id))
                for c in node.on:
                    if c.left not in left_set:
                        errors.append(ValidationError(
                            stage=2, node_id=node_id,
                            error_code="MISSING_COLUMN",
                            detail=f"Left join column {c.left!r} not found. "
                                   f"Available: {sorted(left_set)}",
                            available_columns=sorted(left_set),
                        ))
                    if c.right not in right_set:
                        errors.append(ValidationError(
                            stage=2, node_id=node_id,
                            error_code="MISSING_COLUMN",
                            detail=f"Right join column {c.right!r} not found. "
                                   f"Available: {sorted(right_set)}",
                            available_columns=sorted(right_set),
                        ))

            elif op == "CATALOG":
                # Every CATALOG node must have output_prefix to prevent column
                # name collisions (like SQL table aliases for self-joins).
                if not getattr(node, "output_prefix", None):
                    spec = self.catalog.logical_ops.get(node.name)
                    outputs = [o.name for o in spec.outputs] if spec else []
                    errors.append(ValidationError(
                        stage=2,
                        node_id=node_id,
                        error_code="MISSING_PREFIX",
                        detail=(
                            f"CATALOG node '{node.name}' must have 'output_prefix' "
                            f"(e.g., output_prefix='{node_id}_'). "
                            f"Outputs {outputs} will become ['{node_id}_' + name] "
                            f"and downstream nodes must reference the prefixed names."
                        ),
                    ))
                # Check column references in params/bind exist in upstream schema
                resolved = node.resolved_params()
                for slot, expr in resolved.items():
                    if isinstance(expr, dict) and "col" in expr and len(expr) == 1:
                        src_col = expr["col"]
                        if src_col not in before_set:
                            errors.append(_col_err(src_col, before))
                    elif isinstance(expr, str) and not node.params:
                        # Legacy: bare string in bind is a column ref
                        pass  # already handled by node.bind iteration
                # Legacy bind fallback
                if not node.params:
                    for _slot, src_col in node.bind.items():
                        if src_col not in before_set:
                            errors.append(_col_err(src_col, before))

            elif op in {"SORT", "TOPK"}:
                for b in node.by:
                    if b.key not in before_set:
                        errors.append(_col_err(b.key, before))

            elif op == "DISTINCT":
                for col in (node.subset or []):
                    if col not in before_set:
                        errors.append(_col_err(col, before))

            elif op == "REDUCE":
                for col in node.group_by:
                    if col not in before_set:
                        errors.append(_col_err(col, before))
                for m in node.measures:
                    if m.agg == "PICK_BEST":
                        if m.score and m.score not in before_set:
                            errors.append(_col_err(m.score, before))
                    else:
                        if m.input and m.input not in before_set:
                            errors.append(_col_err(m.input, before))

        return errors

    # ── Stage 3: Catalog validation ───────────────────────────────────────────

    def _stage3_catalog(self, plan: Plan) -> List[ValidationError]:
        errors: List[ValidationError] = []

        for node in plan.nodes:
            if node.op != "CATALOG":
                continue

            logical_op = self.catalog.logical_ops.get(node.name)
            if logical_op is None:
                errors.append(ValidationError(
                    stage=3, node_id=node.id,
                    error_code="UNKNOWN_OPERATOR",
                    detail=f"Operator {node.name!r} is not registered in the catalog.",
                ))
                continue

            # Validate binding params exist in operator spec
            resolved = node.resolved_params()
            for slot in resolved:
                # Only validate column-ref params against binding slots
                expr = resolved[slot]
                is_col_ref = (isinstance(expr, dict) and "col" in expr and len(expr) == 1)
                if is_col_ref and slot not in logical_op.bindings:
                    errors.append(ValidationError(
                        stage=3, node_id=node.id,
                        error_code="INVALID_BIND_SLOT",
                        detail=f"Bind slot {slot!r} is not declared in operator "
                               f"{node.name!r} bindings {sorted(logical_op.bindings)}.",
                    ))

            # Validate const_params constraints
            from cadenza.common.params import StringListParamSpec
            for pname, pspec in logical_op.const_params.items():
                # Get value from resolved params (handles both new and legacy)
                val = resolved.get(pname, node.op_params.get(pname, []))
                if isinstance(pspec, StringListParamSpec) and pspec.min_items is not None:
                    if isinstance(val, list) and len(val) < pspec.min_items:
                        errors.append(ValidationError(
                            stage=3, node_id=node.id,
                            error_code="PARAM_TOO_FEW_ITEMS",
                            detail=(
                                f"Parameter '{pname}' has {len(val)} items "
                                f"but requires at least {pspec.min_items}. "
                                f"Provided: {val}"
                            ),
                        ))

        return errors

    # ── Stage 4: Capability validation ────────────────────────────────────────

    def _stage4_capability(self, plan: Plan) -> List[ValidationError]:
        errors: List[ValidationError] = []

        for node in plan.nodes:
            cap = self.capability.get(node.op)
            if cap is None or cap.validator_fn is None:
                continue

            fix_hint = cap.invalid_examples[0] if cap.invalid_examples else ""

            if node.op == "FILTER":
                for msg in cap.validator_fn(node.where, set(node.tune.keys())):
                    errors.append(ValidationError(
                        stage=4, node_id=node.id,
                        error_code="UNSUPPORTED_PREDICATE",
                        detail=msg, fix_hint=fix_hint,
                    ))

            elif node.op == "MAP":
                for expr in node.adds.values():
                    for msg in _validate_expr_fns(expr, cap.validator_fn):
                        errors.append(ValidationError(
                            stage=4, node_id=node.id,
                            error_code="UNSUPPORTED_FN",
                            detail=msg, fix_hint=fix_hint,
                        ))

            elif node.op == "FLAT_MAP":
                if isinstance(node.emit, FlatMapEmitFn):
                    for msg in cap.validator_fn(node.emit.fn):
                        errors.append(ValidationError(
                            stage=4, node_id=node.id,
                            error_code="UNSUPPORTED_FN",
                            detail=msg, fix_hint=fix_hint,
                        ))

            elif node.op == "REDUCE":
                for m in node.measures:
                    for msg in cap.validator_fn(m.agg):
                        errors.append(ValidationError(
                            stage=4, node_id=node.id,
                            error_code="UNSUPPORTED_AGG",
                            detail=msg, fix_hint=fix_hint,
                        ))

        return errors


# ── Helper ────────────────────────────────────────────────────────────────────

def _validate_expr_fns(expr: Any, validator_fn: Any) -> List[str]:
    """Recursively collect fn validation errors from a MAP Expr tree."""
    errors: List[str] = []
    if isinstance(expr, ExprCall):
        errors += validator_fn(expr.fn)
        for arg in expr.args:
            errors += _validate_expr_fns(arg, validator_fn)
    elif isinstance(expr, dict) and "fn" in expr:
        errors += validator_fn(expr["fn"])
        for arg in expr.get("args", []):
            errors += _validate_expr_fns(arg, validator_fn)
    return errors
