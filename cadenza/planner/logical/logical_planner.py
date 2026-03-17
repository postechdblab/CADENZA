"""
planner/logical/logical_planner.py
────────────────────────────────
LogicalPlanner — converts a natural language intent into a logical Plan.

Flow:
  1. PromptBuilder  → system + user prompt
  2. LMAdapter      → raw JSON string
  3. PlanParser     → Plan object
  4. PlanValidator  → List[ValidationError]
     if errors → inject feedback into next user prompt → retry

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
    from cadenza.planner.logical.examples import ExamplePlan

logger = logging.getLogger(__name__)


# ── LMAdapter Protocol ────────────────────────────────────────────────────────

@runtime_checkable
class LMAdapter(Protocol):
    """Duck-typed LLM interface required by LogicalPlanner.

    Any object implementing complete(system, user) -> str satisfies this.
    """
    def complete(self, system: str, user: str) -> str: ...


# ── PlanningError ─────────────────────────────────────────────────────────────

class PlanningError(Exception):
    """Raised when LogicalPlanner cannot produce a valid plan after max_retries.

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
    """Converts a natural language intent into a logical Plan.

    Args:
        catalog     : CadenzaCatalog — operator registry for prompt + validation.
        lm          : LMAdapter — any object with complete(system, user) -> str.
        capability  : EngineCapabilitySpec — defaults to ENGINE_CAPABILITY.
        max_retries : Maximum number of LLM calls (including the first attempt).
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        lm: Optional[LMAdapter] = None,
        *,
        capability: EngineCapabilitySpec = ENGINE_CAPABILITY,
        max_retries: int = 3,
        use_reflexion: bool = True,
        example_library: Optional[List["ExamplePlan"]] = None,
    ) -> None:
        self._catalog = catalog
        self._lm = lm
        self._capability = capability
        self._max_retries = max_retries
        self._use_reflexion = use_reflexion
        self._prompt_builder = PromptBuilder(catalog, capability, example_library)
        self._parser = PlanParser()
        self._validator = PlanValidator(catalog, capability)

    def plan(
        self,
        intent: str,
        table_schemas: Dict[str, List[str]],
    ) -> Plan:
        """Generate a logical Plan from a natural language intent.

        Args:
            intent        : Natural language task description.
            table_schemas : {table_name: [col, ...]} — available input columns.

        Returns:
            A valid logical Plan (TuneSpec.value = None for all tune params).

        Raises:
            PlanningError : No valid plan produced after max_retries attempts.
        """
        if self._lm is None:
            raise PlanningError(
                "No planning model configured. "
                "Set CadenzaConfig.logical.planning_model to an LLMAdapter before calling sem_filter/sem_map/sem_join."
            )

        system = self._prompt_builder.system_prompt()
        prior_errors: List[ValidationError] = []
        last_raw = ""

        for attempt in range(self._max_retries):
            user = self._prompt_builder.user_prompt(
                intent, table_schemas, prior_errors or None
            )

            raw = self._lm.complete(system, user)
            last_raw = raw
            logger.debug("[planner] attempt=%d raw=%r", attempt + 1, raw[:200])

            # Parse
            try:
                candidate = self._parser.parse(raw)
            except ParseError as e:
                logger.warning("[planner] attempt=%d parse error: %s", attempt + 1, e)
                prior_errors = [ValidationError(
                    stage=0, node_id="", error_code="PARSE_ERROR", detail=str(e),
                )]
                continue

            # Validate
            errors = self._validator.validate(candidate, table_schemas)
            if not errors:
                logger.debug("[planner] attempt=%d valid plan", attempt + 1)
                return candidate

            logger.warning(
                "[planner] attempt=%d validation errors: %s",
                attempt + 1, [e.error_code for e in errors],
            )

            # Reflexion: ask LLM to reflect before retrying
            if self._use_reflexion and attempt < self._max_retries - 1:
                prior_errors = self._reflect(system, errors, candidate=candidate)
            else:
                prior_errors = errors

        raise PlanningError(
            f"Could not produce a valid plan after {self._max_retries} attempts.",
            last_errors=prior_errors,
            last_raw=last_raw,
        )

    # ── Reflexion ─────────────────────────────────────────────────────────────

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
