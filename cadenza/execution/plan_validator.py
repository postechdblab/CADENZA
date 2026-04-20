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

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import ExprCall, FlatMapEmitFn, Plan
from cadenza.execution.capability import ENGINE_CAPABILITY, EngineCapabilitySpec
from cadenza.execution.oracle import ColumnOracle


# ── Helpers: column modality inference for Stage 2b ──────────────────────────

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")
_AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")


def _value_modality(value: Any) -> "str | None":
    """Infer the modality of a single cell value.

    Returns one of ``"string"`` / ``"image"`` / ``"audio"`` / ``None``
    (unknown — e.g. non-image bytes we can't confidently classify, int, float).
    """
    if value is None:
        return None
    # PIL-like image (duck-typed to avoid importing PIL at import time).
    if hasattr(value, "size") and hasattr(value, "mode") and hasattr(value, "tobytes"):
        return "image"
    if isinstance(value, (bytes, bytearray)):
        # Bytes are ambiguous (could be image or audio) — don't claim a
        # modality unless we can sniff it.
        return None
    if isinstance(value, str):
        lower = value.lower()
        if lower.endswith(_IMAGE_EXTS):
            try:
                import os
                if os.path.isfile(value):
                    return "image"
            except (OSError, ValueError):
                pass
        if lower.endswith(_AUDIO_EXTS):
            try:
                import os
                if os.path.isfile(value):
                    return "audio"
            except (OSError, ValueError):
                pass
        return "string"
    return None


def _column_modality_from_samples(
    col: str,
    data_samples: Any,
    before_cols: List[str],
) -> "str | None":
    """Look up a column across data_samples and return its dominant modality.

    Guards against two subtle bugs:

    * Multi-table plans where two tables share a column name — we collect
      modalities from every table whose columns include ``col`` and only
      return a modality when they all agree. Disagreement means we can't
      tell which upstream side the bound column actually refers to, so we
      report ``None`` (i.e. "don't flag").
    * Mixed / sparse rows — a single leading PIL or path value used to
      decide the whole column. We now tally modalities across every
      sampled row and return the majority; if no modality reaches
      majority we return ``None`` rather than guessing.

    Returns ``None`` when no usable sample values are found, tables
    disagree, or the column is genuinely ambiguous.
    """
    if col not in before_cols:
        return None
    try:
        import pandas as pd  # noqa: F401
    except ImportError:
        return None

    per_table_modalities: "list[str]" = []
    for df in data_samples.values():
        if df is None:
            continue
        if col not in getattr(df, "columns", []):
            continue
        series = df[col]
        if len(series) == 0:
            continue
        # Prefer pandas dtype when it's explicitly image/audio (e.g. LOTUS
        # ImageArray → ImageDtype); fall back to per-value tally.
        dtype_name = str(series.dtype).lower()
        if "image" in dtype_name:
            per_table_modalities.append("image")
            continue
        if "audio" in dtype_name:
            per_table_modalities.append("audio")
            continue

        tally: Dict[str, int] = {}
        for pos in range(len(series)):
            v = series.iloc[pos]
            if v is None:
                continue
            m = _value_modality(v)
            if m is None:
                continue
            tally[m] = tally.get(m, 0) + 1
        if not tally:
            continue
        total = sum(tally.values())
        # Only call a winner when it has a strict majority — otherwise the
        # column is mixed/ambiguous and we abstain.
        winner, count = max(tally.items(), key=lambda kv: kv[1])
        if count * 2 > total:
            per_table_modalities.append(winner)

    if not per_table_modalities:
        return None
    if len(set(per_table_modalities)) == 1:
        return per_table_modalities[0]
    return None  # tables disagree on this column name — unsafe to flag


def _modalities_compatible(expected_dtype: str, actual: str) -> bool:
    """Decide whether a concrete column modality may feed a slot dtype.

    ``expected_dtype`` is the operator's declared slot dtype ("string",
    "image", "audio", or something numeric / any). ``actual`` is the column
    modality we inferred from samples. We only reject clear cross-modality
    mismatches — everything else (numeric, unknown, exotic) passes so we
    don't block legitimate plans we simply can't categorise.
    """
    expected = (expected_dtype or "").lower()
    actual = (actual or "").lower()
    if expected in {"image", "audio"} and actual == "string":
        return False
    if expected == "string" and actual in {"image", "audio"}:
        return False
    if expected in {"image", "audio"} and actual in {"image", "audio"} and expected != actual:
        return False
    return True


# ── Helper: extract column references from FILTER where clause ────────────────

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


def _extract_filter_columns(where: Any) -> Set[str]:
    """Extract column names referenced in a FILTER where expression tree."""
    if isinstance(where, dict):
        return _extract_expr_tree_columns(where)
    return set()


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
        data_samples: Any = None,
    ) -> List[ValidationError]:
        """Run all stages. Returns [] if the plan is valid.

        ``data_samples`` (optional): ``{table_name: DataFrame}`` mini-sample
        used by the modality check to verify that CATALOG slots declared as
        e.g. ``image`` or ``audio`` are actually bound to columns carrying
        that modality. When omitted the modality check is skipped.
        """
        errors: List[ValidationError] = []
        errors += self._stage2_columns(plan, table_schemas)
        errors += self._stage2b_modality(plan, table_schemas, data_samples)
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

            if op == "SCAN":
                if node.table not in table_schemas:
                    errors.append(ValidationError(
                        stage=2,
                        node_id=node_id,
                        error_code="UNKNOWN_TABLE",
                        detail=(
                            f"SCAN.table={node.table!r} is not a known table. "
                            f"Available tables: {sorted(table_schemas.keys())}. "
                            f"Use one of those exact names in SCAN (do not use "
                            f"a column name as the table name)."
                        ),
                        available_columns=sorted(table_schemas.keys()),
                    ))

            elif op == "FILTER":
                # Best-effort column reference check for where clause
                filter_cols = _extract_filter_columns(node.where)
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
                spec = self.catalog.logical_ops.get(node.name)
                output_names = [o.name for o in spec.outputs] if spec else []
                # Every CATALOG node must have output_prefix to prevent column
                # name collisions (like SQL table aliases for self-joins).
                if not getattr(node, "output_prefix", None):
                    errors.append(ValidationError(
                        stage=2,
                        node_id=node_id,
                        error_code="MISSING_PREFIX",
                        detail=(
                            f"CATALOG node '{node.name}' must have 'output_prefix' "
                            f"(e.g., output_prefix='{node_id}_'). "
                            f"Outputs {output_names} will become ['{node_id}_' + name] "
                            f"and downstream nodes must reference the prefixed names."
                        ),
                    ))
                else:
                    # The node's output_prefix + output_name must not collide
                    # with any column already in the upstream schema. This is
                    # how "two CATALOG nodes with the same prefix on the same
                    # branch" silently overwrite each other's outputs — the
                    # first one's columns are still in scope, so the second
                    # one's write collides.
                    prefix = node.output_prefix
                    produced = [f"{prefix}{n}" for n in output_names]
                    clashed = [c for c in produced if c in before_set]
                    if clashed:
                        errors.append(ValidationError(
                            stage=2,
                            node_id=node_id,
                            error_code="OUTPUT_COLUMN_COLLISION",
                            detail=(
                                f"CATALOG node '{node.name}' with "
                                f"output_prefix={prefix!r} would produce columns "
                                f"{clashed} that already exist in the upstream "
                                f"schema. Pick a different output_prefix so each "
                                f"CATALOG node writes uniquely-named columns "
                                f"(e.g., 'left_type_', 'right_type_', "
                                f"'left_brand_', 'right_brand_')."
                            ),
                            available_columns=sorted(before_set),
                        ))
                # Check column references in params exist in upstream schema
                resolved = node.resolved_params()
                for slot, expr in resolved.items():
                    if isinstance(expr, dict) and "col" in expr and len(expr) == 1:
                        src_col = expr["col"]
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

    # ── Stage 2b: Slot-modality validation ────────────────────────────────────

    def _stage2b_modality(
        self,
        plan: Plan,
        table_schemas: Dict[str, List[str]],
        data_samples: Any,
    ) -> List[ValidationError]:
        """Verify that CATALOG slot dtypes match the bound column's modality.

        The planner prompt already nudges the LLM toward the right operator
        per modality, but prose alone can produce structurally valid but
        semantically wrong plans (e.g. ``OpTextCls`` consuming an
        ``images`` column). This stage rejects those plans at validation
        time so the retry / refine loop can self-correct.

        Skipped silently when no data_samples are provided — we need at
        least one concrete row to infer the column's actual modality.
        """
        if not data_samples:
            return []

        errors: List[ValidationError] = []
        oracle = ColumnOracle(plan, table_schemas, self.catalog)
        id_map = plan.to_id_map()

        for node_id in plan.topo():
            node = id_map[node_id]
            if node.op != "CATALOG":
                continue
            spec = self.catalog.logical_ops.get(node.name)
            if spec is None or not getattr(spec, "bindings", None):
                continue
            resolved = node.resolved_params()
            for slot, expected_dtype in spec.bindings.items():
                if slot not in resolved:
                    continue
                expr = resolved[slot]
                if not (isinstance(expr, dict) and "col" in expr and len(expr) == 1):
                    continue
                src_col = expr["col"]
                actual = _column_modality_from_samples(
                    src_col, data_samples, oracle.columns_before(node_id),
                )
                if actual is None:
                    continue  # unknown — don't guess
                if not _modalities_compatible(expected_dtype, actual):
                    errors.append(ValidationError(
                        stage=2,
                        node_id=node_id,
                        error_code="MODALITY_MISMATCH",
                        detail=(
                            f"Operator {node.name!r} slot {slot!r} expects "
                            f"dtype {expected_dtype!r}, but column "
                            f"{src_col!r} contains {actual!r} content. "
                            f"Pick an operator whose binding accepts "
                            f"{actual!r} data, or route through a conversion "
                            f"operator first."
                        ),
                    ))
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

            # Validate const_params constraints
            from cadenza.common.params import StringListParamSpec
            resolved = node.resolved_params()
            for pname, pspec in logical_op.const_params.items():
                val = resolved.get(pname, [])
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
