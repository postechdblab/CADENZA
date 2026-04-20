"""
planner/logical/logical_planner.py
────────────────────────────────
LogicalPlanner — converts a natural language intent into seed logical Plans.

Seed Plan Synthesis (from paper §Seed Plan Synthesis):
  Given a semantic operator instance, the planner performs up to B_log
  synthesis attempts; each attempt runs *draft plan synthesis* followed by
  *plan refinement* and yields at most one seed plan.  Refinement is capped
  by b_ref LLM-invoking verification/repair rounds.

Flow per attempt:
  1. PromptBuilder  → system + user prompt
  2. LMAdapter      → raw JSON string           (draft)
  3. PlanParser     → Plan object
  4. PlanValidator  → List[ValidationError]
     if errors → inject feedback → retry         (refinement, up to b_ref)

Exported:
    LMAdapter      (Protocol)
    PlanningError
    LogicalPlanner
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Protocol, runtime_checkable

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.common.logical import Plan
from cadenza.execution.capability import ENGINE_CAPABILITY, EngineCapabilitySpec
from cadenza.execution.plan_validator import PlanValidator, ValidationError
from cadenza.planner.logical.parser import ParseError, PlanParser
from cadenza.planner.logical.prompt import PromptBuilder

if TYPE_CHECKING:
    import pandas as pd
    from cadenza.planner.logical.examples import ExamplePlan

logger = logging.getLogger(__name__)


def _plan_signature(plan: Plan) -> tuple:
    """Compute a semantic signature for a plan based on its CATALOG operators.

    Plans with the same CATALOG operator sequence have the same semantic intent,
    regardless of differences in FILTER/MAP/PROJECT nodes.
    """
    return tuple(n.name for n in plan.nodes if n.op == "CATALOG")


# ── LMAdapter Protocol ────────────────────────────────────────────────────────

@runtime_checkable
class LMAdapter(Protocol):
    """Duck-typed LLM interface required by LogicalPlanner.

    Any object implementing complete(system, user) -> str satisfies this.
    """
    def complete(self, system: str, user: str) -> str: ...


# ── PlanningError ─────────────────────────────────────────────────────────────

class PlanningError(Exception):
    """Raised when LogicalPlanner cannot produce any valid plan.

    Attributes:
        last_errors : ValidationErrors from the final attempt (may be empty
                      if the final failure was a ParseError).
        last_raw    : Raw LLM output from the final attempt.
    """
    def __init__(
        self,
        message: str,
        last_errors: List[ValidationError] = (),
        last_raw: str = "",
    ) -> None:
        super().__init__(message)
        self.last_errors: List[ValidationError] = list(last_errors)
        self.last_raw: str = last_raw


# ── LogicalPlanner ────────────────────────────────────────────────────────────

class LogicalPlanner:
    """Converts a natural language intent into one or more seed logical Plans.

    Args:
        catalog     : CadenzaCatalog — operator registry for prompt + validation.
        lm          : LMAdapter — any object with complete(system, user) -> str.
        capability  : EngineCapabilitySpec — defaults to ENGINE_CAPABILITY.
        b_log       : Number of independent synthesis attempts (B_log).
        b_ref       : Max LLM-invoking refinement rounds per attempt (b_ref).
        use_reflexion : Whether to use LLM reflection for refinement feedback.
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        lm: Optional[LMAdapter] = None,
        *,
        capability: EngineCapabilitySpec = ENGINE_CAPABILITY,
        b_log: int = 3,
        b_ref: int = 2,
        use_reflexion: bool = True,
        example_library: Optional[List["ExamplePlan"]] = None,
    ) -> None:
        self._catalog = catalog
        self._lm = lm
        self._capability = capability
        self._b_log = b_log
        self._b_ref = b_ref
        self._use_reflexion = use_reflexion
        self._prompt_builder = PromptBuilder(catalog, capability, example_library)
        self._parser = PlanParser()
        self._validator = PlanValidator(catalog, capability)

    # ── Public API ─────────────────────────────────────────────────────────

    def plan(
        self,
        intent: str,
        table_schemas: Dict[str, List[str]],
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> Plan:
        """Generate seed plans and return the first valid one.

        Convenience method that calls plan_candidates() and returns the first
        result.  Raises PlanningError if no valid plan is produced.
        """
        plans = self.plan_candidates(intent, table_schemas, data_samples=data_samples)
        if not plans:
            raise PlanningError(
                f"Could not produce any valid plan after {self._b_log} synthesis attempts.",
                last_errors=self._last_errors,
                last_raw=self._last_raw,
            )
        return plans[0]

    def plan_candidates(
        self,
        intent: str,
        table_schemas: Dict[str, List[str]],
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> List[Plan]:
        """Generate up to B_log seed plans via independent synthesis attempts.

        Each attempt runs draft synthesis followed by up to b_ref refinement
        rounds.  Returns all valid plans (may be empty).

        Raises:
            PlanningError : If no planning model is configured.
        """
        if self._lm is None:
            raise PlanningError(
                "No planning model configured. "
                "Set CadenzaConfig.logical.planning_model to an LLMAdapter "
                "before calling sem_filter/sem_map/sem_join."
            )

        system = self._prompt_builder.system_prompt(data_samples=data_samples)
        seeds: List[Plan] = []
        prior_reasonings: List[str] = []
        seen_signatures: set = set()
        self._last_errors: List[ValidationError] = []
        self._last_raw: str = ""

        _MAX_DEDUP_RETRIES = 3  # max extra attempts for dedup rejections
        max_attempts = self._b_log + _MAX_DEDUP_RETRIES
        attempt = 0
        dedup_retries = 0
        while len(seeds) < self._b_log and attempt < max_attempts:
            attempt += 1
            logger.info("[planner] synthesis attempt %d (seeds=%d/%d)", attempt, len(seeds), self._b_log)
            plan, reasoning = self._synthesize_one(
                system, intent, table_schemas, attempt - 1,
                prior_reasonings=prior_reasonings, data_samples=data_samples,
            )
            if plan is not None:
                sig = _plan_signature(plan)
                if sig in seen_signatures:
                    dedup_retries += 1
                    logger.info(
                        "[planner] duplicate signature %s, retry %d/%d",
                        sig, dedup_retries, _MAX_DEDUP_RETRIES,
                    )
                    ops_str = " → ".join(sig) if sig else "no CATALOG"
                    reject_note = (
                        f"{reasoning} "
                        f"[REJECTED: same operators as a previous plan ({ops_str}). "
                        f"Use different CATALOG operators.]"
                    )
                    prior_reasonings.append(reject_note)
                    continue
                seen_signatures.add(sig)
                seeds.append(plan)
                dedup_retries = 0  # reset on success
                if reasoning:
                    prior_reasonings.append(reasoning)
            else:
                # synthesis failed (parse/validation error) — counts as attempt
                dedup_retries += 1

        logger.info("[planner] %d/%d seed plans produced", len(seeds), self._b_log)
        return seeds

    # ── Private: single synthesis attempt ──────────────────────────────────

    def _synthesize_one(
        self,
        system: str,
        intent: str,
        table_schemas: Dict[str, List[str]],
        seed_idx: int,
        prior_reasonings: Optional[List[str]] = None,
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> tuple[Optional[Plan], str]:
        """Run one synthesis attempt: draft + up to b_ref refinement rounds.

        Returns (valid Plan, reasoning) or (None, "") if all rounds fail.
        """
        prior_errors: List[ValidationError] = []
        last_raw = ""

        # 1 draft + b_ref refinement rounds = (1 + b_ref) total LLM calls max
        total_rounds = 1 + self._b_ref

        for round_idx in range(total_rounds):
            is_draft = (round_idx == 0)
            reasonings_for_prompt = prior_reasonings if is_draft else None
            user = self._prompt_builder.user_prompt(
                intent, table_schemas, prior_errors or None,
                prior_reasonings=reasonings_for_prompt,
                data_samples=data_samples,
            )

            raw = self._lm.complete(system, user)
            last_raw = raw
            phase = "draft" if is_draft else f"refine-{round_idx}"
            logger.debug(
                "[planner] seed=%d %s raw=%r",
                seed_idx, phase, raw[:200],
            )

            # Parse
            try:
                candidate, reasoning = self._parser.parse(raw)
            except ParseError as e:
                logger.warning(
                    "[planner] seed=%d %s parse error: %s",
                    seed_idx, phase, e,
                )
                prior_errors = [ValidationError(
                    stage=0, node_id="", error_code="PARSE_ERROR", detail=str(e),
                )]
                continue

            # Validate
            errors = self._validator.validate(candidate, table_schemas, data_samples=data_samples)
            if not errors:
                ops = " → ".join(
                    f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
                    for n in candidate.nodes
                )
                logger.info("[planner] seed=%d %s → valid plan: %s", seed_idx, phase, ops)
                return candidate, reasoning

            logger.warning(
                "[planner] seed=%d %s validation errors: %s",
                seed_idx, phase, [e.error_code for e in errors],
            )
            for e in errors:
                logger.warning(
                    "[planner] seed=%d %s   · %s @ %s: %s",
                    seed_idx, phase, e.error_code, e.node_id, e.detail,
                )
            # Dump the rejected plan for debugging.
            try:
                import json as _json
                node_dump = []
                for n in candidate.nodes:
                    nd = {"id": n.id, "op": n.op}
                    for fld in ("table", "input", "name", "output_prefix", "left", "right"):
                        v = getattr(n, fld, None)
                        if v is not None:
                            nd[fld] = v
                    node_dump.append(nd)
                logger.warning(
                    "[planner] seed=%d %s rejected plan nodes: %s",
                    seed_idx, phase, _json.dumps(node_dump),
                )
            except Exception:  # pragma: no cover
                pass

            # Refinement: use reflexion if enabled and not last round
            if self._use_reflexion and round_idx < total_rounds - 1:
                prior_errors = self._reflect(system, errors, candidate=candidate)
            else:
                prior_errors = errors

        logger.warning(
            "[planner] seed=%d failed after %d rounds, last_raw=%r",
            seed_idx, total_rounds, last_raw[:200],
        )
        self._last_errors = prior_errors
        self._last_raw = last_raw
        return None, ""

    # ── Reflexion ─────────────────────────────────────────────────────────

    def _reflect(
        self,
        system: str,
        errors: List[ValidationError],
        *,
        candidate: Optional[Plan] = None,
    ) -> List[ValidationError]:
        """Ask the LLM to reflect on its errors with structural context.

        Returns a synthetic ValidationError list whose detail is the LLM's
        reflection text — this gets injected into the next user prompt so the
        LLM corrects with self-understanding rather than raw error strings.
        """
        import json

        error_lines = "\n".join(
            f"  - node \"{e.node_id}\" ({e.error_code}): {e.detail}"
            for e in errors
        )

        reflection_user = f"Your plan had the following errors:\n{error_lines}\n\n"

        # Include the failed plan structure so the LLM can reference its own output
        if candidate is not None:
            node_summary = json.dumps(
                [{"id": n.id, "op": n.op} for n in candidate.nodes],
                indent=2,
            )
            reflection_user += f"Your plan structure was:\n{node_summary}\n\n"

        # Require concrete, structural analysis instead of abstract reflection
        reflection_user += (
            "Analyze each error:\n"
            "1. Which node caused it and why.\n"
            "2. What column or reference was wrong.\n"
            "3. What the correct value should be, based on the table schemas.\n"
            "Do NOT output a plan yet — only your analysis."
        )

        reflection_text = self._lm.complete(system, reflection_user)
        logger.debug("[planner] reflection: %r", reflection_text[:200])

        # Wrap reflection as a single pseudo-error so user_prompt includes it
        return [ValidationError(
            stage=0,
            node_id="",
            error_code="REFLECTION",
            detail=(
                f"Your analysis:\n{reflection_text}\n\n"
                "Now output the corrected plan."
            ),
        )]

    # ── Sample execution refinement ──────────────────────────────────────

    def refine_with_error(
        self,
        plan: Plan,
        error_msg: str,
        intent: str,
        table_schemas: Dict[str, List[str]],
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
        max_retries: int = 2,
    ) -> Optional[Plan]:
        """Refine a plan that crashed during sample execution.

        Preserves the original plan's structure/intent and only fixes the
        specific error (e.g. column references, node parameters).
        Returns the fixed plan, or None after max_retries.
        """
        system = self._prompt_builder.system_prompt(data_samples=data_samples)
        plan_json = plan.to_json()
        ops = " → ".join(
            f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
            for n in plan.nodes
        )

        prior_errors = [ValidationError(
            stage=0, node_id="", error_code="EXEC_ERROR",
            detail=(
                f"Your plan crashed during execution.\n"
                f"Error: {error_msg}\n\n"
                f"Original plan JSON (KEEP THE SAME APPROACH AND NODE TYPES):\n"
                f"{plan_json}\n\n"
                f"Fix ONLY the error. Do NOT change the overall strategy — "
                f"keep the same operator sequence ({ops}). "
                f"Only fix column references, parameters, or node config "
                f"that caused the crash."
            ),
        )]

        for attempt in range(max_retries):
            user = self._prompt_builder.user_prompt(
                intent, table_schemas, prior_errors,
                data_samples=data_samples,
            )
            raw = self._lm.complete(system, user)

            try:
                candidate, reasoning = self._parser.parse(raw)
            except ParseError as e:
                logger.warning("[planner] exec-refine attempt %d parse error: %s", attempt, e)
                prior_errors = [ValidationError(
                    stage=0, node_id="", error_code="PARSE_ERROR", detail=str(e),
                )]
                continue

            errors = self._validator.validate(candidate, table_schemas, data_samples=data_samples)
            if errors:
                logger.warning("[planner] exec-refine attempt %d validation errors: %s", attempt, [e.error_code for e in errors])
                prior_errors = errors
                continue

            ops_new = " → ".join(
                f"CATALOG({n.name})" if n.op == "CATALOG" and hasattr(n, "name") else n.op
                for n in candidate.nodes
            )
            logger.info("[planner] exec-refine attempt %d → valid plan: %s", attempt, ops_new)
            return candidate

        return None
