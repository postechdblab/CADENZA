"""
planner/physical/compiler.py
──────────────────────────────────────────
PhysicalPlanCompiler — compiles logical Plans into PhysicalPlans.

For each CatalogNode in a Plan:
  Phase 1a: Populate node.tune from PhysicalOperator.param_space
  Phase 1b: Synthesize router_fn (via LLM or random fallback)

Non-CATALOG nodes pass through unchanged.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.catalog.physical_operator import EnrichmentStage
from cadenza.common.logical import Plan, TuneSpec
from cadenza.common.params import IntParamSpec
from cadenza.common.physical import PhysicalPlan
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.planner.physical.router.router_factory import RouterFactory

logger = logging.getLogger(__name__)


class PhysicalPlanCompiler:
    """Compiles a list of logical Plans into PhysicalPlans.

    For each CATALOG node:
      1. Fills ``node.tune`` with TuneSpec entries from ``op.param_space``
         so the optimizer has ranges/defaults to work with.
      2. Synthesizes a ``router_fn`` (data-aware via LLM, or random).

    Template deduplication: nodes sharing the same ``(op_name, op_params_json)``
    key are compiled once; the result is reused across plans.
    """

    def __init__(
        self,
        config: PhysicalConfig,
        catalog: CadenzaCatalog,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> None:
        import threading
        self.config = config
        self.catalog = catalog
        self.executor = executor or ThreadPoolExecutor(max_workers=config.max_workers)
        self._router_cache: Dict[str, Callable] = {}
        self._router_lock = threading.Lock()
        self._symbolic_cache: Dict[str, Any] = {}
        self._symbolic_lock = threading.Lock()
        self.instruction: Optional[str] = None
        self.sample_df: Optional[Any] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def compile_plans(self, logical_plans: List[Plan]) -> List[PhysicalPlan]:
        """Compile a list of logical Plans in parallel."""
        futures = {
            self.executor.submit(self.compile_plan, plan): i
            for i, plan in enumerate(logical_plans)
        }
        results: Dict[int, PhysicalPlan] = {}
        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                results[idx] = fut.result()
            except Exception as e:
                logger.error("[PhysicalPlanCompiler] compile_plan failed: %s", e, exc_info=True)
        return [results[i] for i in range(len(logical_plans)) if i in results]

    def compile_plan(self, plan: Plan) -> PhysicalPlan:
        """Compile a single logical Plan into a PhysicalPlan."""
        new_nodes = []
        router_fns: Dict[str, Callable] = {}

        for node in plan.nodes:
            if node.op != "CATALOG":
                new_nodes.append(node)
                continue

            op = self.catalog.get_operator(node.name)
            if op is None:
                logger.warning(
                    "[PhysicalPlanCompiler] No physical operator for %r; skipping tune.",
                    node.name,
                )
                new_nodes.append(node)
                continue

            # Phase 1a-pre: synthesize symbolic stage if enabled
            if self.config.planning_lm is not None:
                self._maybe_add_symbolic_stage(node.name, op)

            # Phase 1a: populate node.tune from op.param_space
            new_tune = dict(node.tune)
            for pname, spec in op.param_space.items():
                if pname not in new_tune:
                    mid = (spec.low + spec.high) / 2.0
                    is_int = isinstance(spec, IntParamSpec)
                    new_tune[pname] = TuneSpec(
                        default=mid,
                        range=(spec.low, spec.high),
                        param_type="int" if is_int else "float",
                        step=int(spec.step) if is_int else 1,
                    )
            tuned_node = node.model_copy(update={"tune": new_tune})
            new_nodes.append(tuned_node)

            # Phase 1b: synthesize router_fn
            router_fn = self._get_or_synthesize_router(node.name, node.params, op)
            router_fns[node.id] = router_fn

        new_plan = plan.model_copy(update={"nodes": new_nodes})
        return PhysicalPlan(plan=new_plan, router_fns=router_fns, output=new_plan.output)

    # ── Router synthesis ──────────────────────────────────────────────────────

    def _get_or_synthesize_router(
        self, op_name: str, params: Dict[str, Any], op: Any
    ) -> Callable:
        """Return cached or newly synthesized router_fn for this operator.

        Cache key is op_name only (not params) because the router is based
        on the operator's data contract (schema/stages), not the specific params.
        Thread-safe: uses a lock to prevent duplicate synthesis when compile_plans
        runs in parallel.
        """
        if op_name in self._router_cache:
            return self._router_cache[op_name]

        # Synthesize under lock to prevent race conditions in parallel compilation
        with self._router_lock:
            # Double-check after acquiring lock
            if op_name in self._router_cache:
                return self._router_cache[op_name]

            router_fn = self._synthesize_router(op_name, op)
            self._router_cache[op_name] = router_fn
            return router_fn

    def _synthesize_router(self, op_name: str, op: Any) -> Callable:
        """Synthesize a router_fn for a PhysicalOperator."""
        routable = [s for s in op.stages if not isinstance(s, EnrichmentStage)]

        if len(routable) <= 1:
            # Single stage — routing is unnecessary
            from cadenza.catalog.physical_operator import _constant_router
            return _constant_router

        stage_names = [s.role for s in routable]

        if self.config.router_strategy == "random" or self.config.planning_lm is None:
            logger.info(
                "[PhysicalPlanCompiler] Using random router for %r (strategy=%r, lm=%s)",
                op_name, self.config.router_strategy,
                "None" if self.config.planning_lm is None else "set",
            )
            return RouterFactory.create_random(op_name)

        # Build data_contract from LogicalOpSpec
        data_contract = self._build_data_contract(op_name)
        spec = self.catalog.logical_ops.get(op_name)
        bindings = dict(spec.bindings) if spec and spec.bindings else None
        logger.info(
            "[PhysicalPlanCompiler] Synthesizing generative router for %r ...", op_name
        )
        return RouterFactory.create_generative(
            lm=self.config.planning_lm,
            data_contract=data_contract,
            stage_names=stage_names,
            bindings=bindings,
        )

    def _build_data_contract(self, op_name: str) -> str:
        """Build a human-readable data contract string from the LogicalOpSpec."""
        spec = self.catalog.logical_ops.get(op_name)
        if spec is None:
            return f"Operator: {op_name}"

        lines = [
            f"Operator: {spec.name}",
            f"Modality: {spec.modality}",
            f"Type: {spec.op_type}",
            f"Description: {spec.description}",
        ]

        # Explicit df column allowlist (bindings only). Without this the
        # LLM often treats literal param names (e.g. `predicates`,
        # `question`) as df columns and generates df["predicates"] →
        # KeyError on verify. Keep this section BEFORE the literal-params
        # list so the model reads "columns" first.
        binding_slots = list((spec.bindings or {}).keys())
        if binding_slots:
            cols_list = ", ".join(f'"{s}"' for s in binding_slots)
            lines.append(f"df columns (the ONLY names valid inside df[...]): [{cols_list}]")
        else:
            lines.append("df columns: [] (no row-level inputs — operator is purely literal)")

        lines.append("Row-level inputs (bindings) — always safe to read from df:")
        for slot, dtype in (spec.bindings or {}).items():
            lines.append(f"  df[{slot!r}] : {dtype}")

        const_names = list((spec.const_params or {}).keys())
        if const_names:
            lines.append(
                "Literal (const) params — scalar config values, NEVER columns. "
                "DO NOT write df[...] with any of these names:"
            )
            for pname in const_names:
                lines.append(f"  {pname}  (literal — not in df)")

        if len(binding_slots) >= 2:
            slots = ", ".join(binding_slots)
            lines.append(
                f"Input type: PAIR — features should capture the RELATIONSHIP "
                f"between {slots} (e.g. lexical overlap, length ratio, containment, "
                f"negation asymmetry) rather than individual column properties."
            )
        lines.append("Outputs:")
        for out in (spec.outputs or []):
            lines.append(f"  {out.name}: {out.dtype}")

        return "\n".join(lines)

    # ── Symbolic stage synthesis ─────────────────────────────────────────────

    def _maybe_add_symbolic_stage(self, op_name: str, op: Any) -> None:
        """Synthesize and prepend a symbolic stage to the operator if possible."""
        from cadenza.catalog.physical_operator import (
            ScoreStage, BinaryStage, FnBackend, build_param_space,
        )

        # Check operator's symbolic_mode
        spec = self.catalog.logical_ops.get(op_name)
        if spec is None or spec.symbolic_mode == "none":
            return

        # Skip if operator already has a symbolic stage
        if any(s.role == "symbolic" for s in op.stages):
            return

        # Cache key includes instruction since symbolic logic is instruction-dependent
        cache_key = f"{op_name}::{self.instruction or ''}"
        with self._symbolic_lock:
            if cache_key in self._symbolic_cache:
                fn = self._symbolic_cache[cache_key]
            else:
                from cadenza.planner.physical.symbolic_factory import SymbolicStageFactory
                factory = SymbolicStageFactory(
                    lm=self.config.planning_lm,
                    mode=spec.symbolic_mode,
                )
                data_contract = self._build_data_contract(op_name)
                fn = factory.synthesize(
                    instruction=self.instruction or "",
                    data_contract=data_contract,
                    sample_df=self.sample_df,
                )
                self._symbolic_cache[cache_key] = fn

        if fn is None:
            return

        if spec.symbolic_mode == "score":
            symbolic_stage = ScoreStage(
                role="symbolic",
                backend=FnBackend(fn=fn),
                score_col="_symbolic_score",
            )
        else:  # binary
            symbolic_stage = BinaryStage(
                role="symbolic",
                backend=FnBackend(fn=fn),
                output_col="_symbolic_output",
            )

        # Prepend symbolic stage before existing stages
        op.stages.insert(0, symbolic_stage)
        op.param_space = build_param_space(op.stages)
