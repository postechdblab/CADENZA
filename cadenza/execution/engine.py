"""
execution/engine.py
────────────────────────────────
CadenzaEngine — executes a physical (or logical-with-defaults) Plan.

Usage:
    engine = CadenzaEngine(catalog, rm=rm, strict=True)
    result = engine.execute(plan, tables={"docs": df})
    print(result.output)
"""
from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from cadenza.common.constants import TRACK_ID_COL

import pandas as pd

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import (
    Plan,
    node_inputs,
    topo_levels,
)
from cadenza.common.physical import build_catalog_params
from cadenza.execution.exprs import (
    _align_union_input,
    _apply_anti_join,
    _apply_filter,
    _apply_flat_map,
    _apply_reduce,
    _apply_semi_join,
    _coerce as _coerce_expr,
    eval_expr,
)
from cadenza.catalog.physical_operator import ResourceBackend
from cadenza.common.logical import ExprCall, ExprCol, ExprTune
from cadenza.execution.result import ExecutionError, ExecutionResult, NodeStat


def _resolve_col_name(ref: Any) -> str:
    """Extract column name from plain string or {"col": "X"} dict."""
    if isinstance(ref, str):
        return ref
    if isinstance(ref, dict) and "col" in ref:
        return ref["col"]
    if isinstance(ref, ExprCol):
        return ref.col
    return str(ref)


class CadenzaEngine:
    """Executes a Cadenza Plan against a set of input tables.

    Args:
        catalog     : CadenzaCatalog — used to resolve CATALOG node operators.
        rm          : ResourceManager — required for CATALOG nodes. Pass None to
                      execute plans with no CATALOG nodes.
        strict      : If True (default), FILTER parse failures raise ExecutionError.
                      If False, they return an empty DataFrame with a WARNING log.
        max_workers : Maximum threads for parallel execution of independent nodes.
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        rm: Any = None,
        strict: bool = True,
        max_workers: int = 4,
    ) -> None:
        self.catalog = catalog
        self.rm = rm
        self.strict = strict
        self._max_workers = max_workers

    # ── Public API ────────────────────────────────────────────────────────────

    def execute(
        self,
        plan: Plan,
        tables: Dict[str, pd.DataFrame],
        *,
        router_fns: Optional[Dict[str, Any]] = None,
    ) -> ExecutionResult:
        """Execute plan against tables and return ExecutionResult.

        Steps:
          1. _validate_plan() — fail-fast pre-checks.
          2. Execute nodes in topological order.
          3. Return ExecutionResult with output df and per-node stats.

        Args:
            router_fns: Optional per-node router callables.  When provided,
                        the CATALOG node's operator gets a shallow copy with
                        router_fn replaced — the shared catalog instance is
                        never mutated.
        """
        self._validate_plan(plan, tables)
        self._cascade_stats: Dict[str, list] = {}

        pinned = self._pin_plan_resources(plan)
        try:
            node_map = plan.to_id_map()
            buffers: Dict[str, pd.DataFrame] = {}
            stats: List[NodeStat] = []

            for level in topo_levels(node_map):
                if len(level) == 1:
                    self._exec_single(
                        level[0], node_map, buffers, tables, router_fns, stats,
                    )
                else:
                    self._exec_parallel(
                        level, node_map, buffers, tables, router_fns, stats,
                    )

            return ExecutionResult(
                output=buffers[plan.output],
                stats=stats,
                cascade_stats=self._cascade_stats,
            )
        finally:
            self._unpin_resources(pinned)

    # ── Level execution ─────────────────────────────────────────────────────────

    def _exec_single(
        self,
        node_id: str,
        node_map: Dict[str, Any],
        buffers: Dict[str, pd.DataFrame],
        tables: Dict[str, pd.DataFrame],
        router_fns: Optional[Dict[str, Any]],
        stats: List[NodeStat],
    ) -> None:
        """Execute a single node directly (no thread overhead)."""
        node = node_map[node_id]
        rows_in = self._rows_in(node, buffers, tables)
        t0 = time.perf_counter()
        out_df = self._execute_node(node, buffers, tables, router_fns=router_fns)
        stats.append(NodeStat(
            node_id=node_id,
            op=node.op,
            rows_in=rows_in,
            rows_out=len(out_df),
            wall_sec=time.perf_counter() - t0,
        ))
        buffers[node_id] = out_df

    def _exec_parallel(
        self,
        node_ids: List[str],
        node_map: Dict[str, Any],
        buffers: Dict[str, pd.DataFrame],
        tables: Dict[str, pd.DataFrame],
        router_fns: Optional[Dict[str, Any]],
        stats: List[NodeStat],
    ) -> None:
        """Execute independent nodes concurrently via ThreadPoolExecutor."""
        results: Dict[str, Tuple[pd.DataFrame, NodeStat]] = {}
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {}
            for node_id in node_ids:
                node = node_map[node_id]
                rows_in = self._rows_in(node, buffers, tables)
                fut = pool.submit(
                    self._execute_node_timed,
                    node, node_id, rows_in, buffers, tables, router_fns,
                )
                futures[fut] = node_id

            for fut in as_completed(futures):
                nid = futures[fut]
                out_df, stat = fut.result()  # propagates exceptions
                results[nid] = (out_df, stat)

        # Write all results to buffers after all threads complete
        for nid, (out_df, stat) in results.items():
            buffers[nid] = out_df
            stats.append(stat)

    def _execute_node_timed(
        self,
        node: Any,
        node_id: str,
        rows_in: int,
        buffers: Dict[str, pd.DataFrame],
        tables: Dict[str, pd.DataFrame],
        router_fns: Optional[Dict[str, Any]],
    ) -> Tuple[pd.DataFrame, NodeStat]:
        """Execute a single node and return (out_df, NodeStat)."""
        t0 = time.perf_counter()
        out_df = self._execute_node(node, buffers, tables, router_fns=router_fns)
        stat = NodeStat(
            node_id=node_id,
            op=node.op,
            rows_in=rows_in,
            rows_out=len(out_df),
            wall_sec=time.perf_counter() - t0,
        )
        return out_df, stat

    # ── Pin / Unpin ────────────────────────────────────────────────────────────

    def _pin_plan_resources(self, plan: "Plan") -> set:
        """Pin all ResourceBackend specs used by CATALOG nodes in the plan."""
        if self.rm is None:
            return set()
        cache_mgr = getattr(self.rm, '_gpu_cache', None)
        if cache_mgr is None:
            return set()

        specs: set = set()
        for node in plan.nodes:
            if node.op != "CATALOG":
                continue
            operator = self.catalog.get_operator(node.name)
            if operator is None:
                continue
            for stage in getattr(operator, 'stages', []):
                backend = getattr(stage, 'backend', None)
                if isinstance(backend, ResourceBackend):
                    specs.add(str(backend.spec))

        for spec in specs:
            cache_mgr.pin(spec)
        return specs

    def _unpin_resources(self, pinned: set) -> None:
        """Unpin all previously pinned resource specs."""
        if not pinned or self.rm is None:
            return
        cache_mgr = getattr(self.rm, '_gpu_cache', None)
        if cache_mgr is None:
            return
        for spec in pinned:
            cache_mgr.unpin(spec)

    # ── Validation ────────────────────────────────────────────────────────────

    def _validate_plan(self, plan: Plan, tables: Dict[str, pd.DataFrame]) -> None:
        """Fail-fast checks before execution begins."""
        if not plan.is_physical():
            warnings.warn(
                "Plan is not physical (some tune.value not set). Executing with defaults.",
                UserWarning,
                stacklevel=3,
            )

        # Structural + column + catalog + capability validation
        from cadenza.execution.plan_validator import PlanValidator
        table_schemas = {name: list(df.columns) for name, df in tables.items()}
        errors = PlanValidator(self.catalog).validate(plan, table_schemas)
        if errors:
            e = errors[0]
            raise ExecutionError(e.detail, node_id=e.node_id)

        # Physical resource check (PlanValidator doesn't know about rm)
        catalog_nodes = [n for n in plan.nodes if n.op == "CATALOG"]
        if catalog_nodes and self.rm is None:
            raise ExecutionError(
                "Plan contains CATALOG nodes but rm=None. Provide a ResourceManager.",
                node_id=catalog_nodes[0].id,
            )

        # Physical operator availability check
        for node in catalog_nodes:
            if self.catalog.get_operator(node.name) is None:
                raise ExecutionError(
                    f"Operator {node.name!r} has no physical implementation.",
                    node_id=node.id,
                )

    # ── Node dispatch ─────────────────────────────────────────────────────────

    def _execute_node(
        self,
        node: Any,
        buffers: Dict[str, pd.DataFrame],
        tables: Dict[str, pd.DataFrame],
        *,
        router_fns: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        op = node.op

        if op == "SCAN":
            if node.table not in tables:
                raise KeyError(f"Table not found: {node.table!r}")
            df = tables[node.table].copy()
            if TRACK_ID_COL not in df.columns:
                df[TRACK_ID_COL] = range(len(df))
            return df

        if op == "PROJECT":
            df = buffers[node.input]
            # Auto-preserve TRACK_ID_COL: it's a system column invisible to the
            # logical plan.  The LLM never sees it in table_schemas, so it won't
            # include it in 'keep'.  We inject it silently so downstream evaluators
            # and the orchestrator can still match rows back to the original input.
            keep = [_resolve_col_name(k) for k in node.keep]
            if TRACK_ID_COL in df.columns and TRACK_ID_COL not in keep:
                keep.append(TRACK_ID_COL)
            result = df[[c for c in keep if c in df.columns]].copy()
            if node.rename:
                result = result.rename(columns=node.rename)
            return result.reset_index(drop=True)

        if op == "FILTER":
            return _apply_filter(
                buffers[node.input], node.where, node.tune, strict=self.strict
            )

        if op == "MAP":
            # Sequential eval: each expression can reference columns added
            # by earlier expressions in the same MAP node (matches original).
            df = buffers[node.input].copy()
            for col, expr in node.adds.items():
                df[col] = eval_expr(df, expr)
            return df

        if op == "FLAT_MAP":
            return _apply_flat_map(buffers[node.input], node.emit)

        if op == "JOIN":
            left = buffers[node.left]
            right = buffers[node.right]
            left_on = [_resolve_col_name(c.left) for c in node.on]
            right_on = [_resolve_col_name(c.right) for c in node.on]
            suffixes = ("_x", "_y")
            if node.suffixes:
                suffixes = (
                    node.suffixes.get("left", "_x"),
                    node.suffixes.get("right", "_y"),
                )
            return left.merge(
                right,
                left_on=left_on,
                right_on=right_on,
                how=node.how.lower(),
                suffixes=suffixes,
            ).reset_index(drop=True)

        if op == "SEMI_JOIN":
            return _apply_semi_join(buffers[node.left], buffers[node.right], node.on)

        if op == "ANTI_JOIN":
            return _apply_anti_join(buffers[node.left], buffers[node.right], node.on)

        if op == "REDUCE":
            group_by = [_resolve_col_name(g) for g in node.group_by]
            return _apply_reduce(buffers[node.input], group_by, node.measures)

        if op == "DISTINCT":
            df = buffers[node.input]
            subset = [_resolve_col_name(s) for s in node.subset] if node.subset else None
            return df.drop_duplicates(subset=subset).reset_index(drop=True)

        if op == "SORT":
            df = buffers[node.input]
            keys = [_resolve_col_name(b.key) for b in node.by]
            ascending = [b.order == "ASC" for b in node.by]
            return df.sort_values(by=keys, ascending=ascending).reset_index(drop=True)

        if op == "TOPK":
            df = buffers[node.input]
            keys = [_resolve_col_name(b.key) for b in node.by]
            ascending = [b.order == "ASC" for b in node.by]
            return df.sort_values(by=keys, ascending=ascending).head(node.k).reset_index(drop=True)

        if op == "LIMIT":
            return buffers[node.input].head(node.n).reset_index(drop=True)

        if op == "UNION":
            parts = [
                _align_union_input(buffers[inp], node.align.get(inp, {}), node.schema_cols)
                for inp in node.inputs
            ]
            result = pd.concat(parts, ignore_index=True)
            if not node.all:
                result = result.drop_duplicates().reset_index(drop=True)
            return result

        if op == "CATALOG":
            return self._execute_catalog(node, buffers, router_fns=router_fns)

        raise ExecutionError(f"Unknown op: {node.op!r}", node_id=node.id)

    # ── CatalogNode execution ─────────────────────────────────────────────────

    def _execute_catalog(
        self,
        node: Any,
        buffers: Dict[str, pd.DataFrame],
        *,
        router_fns: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        in_df = buffers[node.input]

        # Resolve unified params
        resolved = node.resolved_params()

        # Resolve ALL params into df columns — operators read everything from df.
        # Column refs → copy column, expressions → eval, literals → broadcast.
        col_assigns: Dict[str, str] = {}
        literal_params: Dict[str, Any] = {}  # still passed to build_catalog_params for metadata
        expr_assigns: Dict[str, Any] = {}
        literal_assigns: Dict[str, Any] = {}  # literals also go into df
        tune_vals = {k: v.effective() for k, v in node.tune.items()} if node.tune else {}

        for slot, expr in resolved.items():
            coerced = _coerce_expr(expr)
            if isinstance(coerced, ExprCol):
                if coerced.col not in in_df.columns:
                    raise ExecutionError(
                        f"Column {coerced.col!r} not found for param {slot!r}. "
                        f"Available: {list(in_df.columns)}",
                        node_id=node.id,
                    )
                col_assigns[slot] = coerced.col
            elif isinstance(coerced, (ExprCall, ExprTune)):
                expr_assigns[slot] = coerced
            else:
                literal_params[slot] = expr
                literal_assigns[slot] = expr

        # Build working df: ALL params become columns
        working_df = in_df.copy()
        for slot, src_col in col_assigns.items():
            if slot != src_col:
                working_df[slot] = in_df[src_col]
        for slot, expr in expr_assigns.items():
            working_df[slot] = eval_expr(in_df, expr, tune=tune_vals)
        for slot, val in literal_assigns.items():
            if slot not in working_df.columns:
                working_df[slot] = [val] * len(working_df)
        df_view = working_df

        # 2. Build params: literal_params + tune.effective() + meta keys
        params = build_catalog_params(node, literal_params=literal_params)

        # 3. Execute operator
        op = self.catalog.get_operator(node.name)
        # op is guaranteed non-None by _validate_plan

        # 4. Inject router_fn per-node without mutating the shared catalog instance
        if router_fns and node.id in router_fns:
            import copy
            op = copy.copy(op)
            op.router_fn = router_fns[node.id]

        out_df, err = op.execute(df_view, params, rm=self.rm)
        if err is not None:
            raise ExecutionError(
                f"Operator {node.name!r} failed:\n{err}",
                node_id=node.id,
            )

        # Defensive: treat a None result as an empty frame with the working
        # schema. Some FLAT_MAP / cascade corner cases historically returned
        # None to signal "zero emissions" which used to crash downstream
        # `.columns` accessors.
        if out_df is None:
            out_df = working_df.iloc[0:0].copy()

        # Capture cascade stats from the (possibly copied) operator
        if hasattr(op, "last_cascade_stats") and op.last_cascade_stats:
            self._cascade_stats[node.id] = op.last_cascade_stats

        # 4. MAP: merge ALL output columns back into in_df.
        # This preserves original columns AND picks up any modifications
        # the operator made to existing columns (matching original LOTUS behavior).
        if op.op_type == "MAP" and len(out_df) == len(in_df):
            merged = in_df.reset_index(drop=True).copy()
            for c in out_df.columns:
                merged[c] = out_df[c].values
            out_df = merged

        # 5. Apply output_prefix to new columns
        if node.output_prefix:
            original_cols = set(in_df.columns)
            rename_map = {
                c: f"{node.output_prefix}{c}"
                for c in out_df.columns
                if c not in original_cols
            }
            if rename_map:
                out_df = out_df.rename(columns=rename_map)

        return out_df.reset_index(drop=True)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _rows_in(
        self,
        node: Any,
        buffers: Dict[str, pd.DataFrame],
        tables: Dict[str, pd.DataFrame],
    ) -> int:
        op = node.op
        if op == "SCAN":
            return 0
        if op in {"JOIN", "SEMI_JOIN", "ANTI_JOIN"}:
            return len(buffers.get(node.left, pd.DataFrame())) + len(
                buffers.get(node.right, pd.DataFrame())
            )
        if op == "UNION":
            return sum(len(buffers.get(i, pd.DataFrame())) for i in node.inputs)
        return len(buffers.get(getattr(node, "input", ""), pd.DataFrame()))
