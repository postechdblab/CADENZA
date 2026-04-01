"""
planner/logical/prompt.py
──────────────────────────────
PromptBuilder — builds system and user prompts for the Logical Planner.

All content is derived from:
  - ENGINE_CAPABILITY  → node type reference (syntax_rules + examples)
  - CadenzaCatalog     → available operator descriptions (llm_dict)
  - table_schemas      → column context
  - ValidationErrors   → retry feedback

No hardcoded capability text — adding a node type or operator automatically
appears in the prompt.

Exported:
    PromptBuilder
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Dict, List, Optional

from cadenza.catalog.catalog import CadenzaCatalog
from cadenza.execution.capability import ENGINE_CAPABILITY, EngineCapabilitySpec
from cadenza.execution.plan_validator import ValidationError
from cadenza.planner.logical.sample_policy import SamplePolicyRegistry

if TYPE_CHECKING:
    import pandas as pd
    from cadenza.common.logical import Plan
    from cadenza.planner.logical.examples import ExamplePlan


# ── Plan schema stub (shown to LLM for structural reference) ──────────────────

_PLAN_SCHEMA = """\
{
  "version": "cadenza_plan_v1",
  "nodes": [
    {"id": "n0", "op": "SCAN", "table": "<table_name>"},
    ...
  ],
  "output": "<last_node_id>"
}"""


# ── PromptBuilder ─────────────────────────────────────────────────────────────

class PromptBuilder:
    """Builds system and user prompts for the LogicalPlanner.

    Args:
        catalog    : CadenzaCatalog — provides operator descriptions.
        capability : EngineCapabilitySpec — provides node type rules/examples.
                     Defaults to ENGINE_CAPABILITY singleton.
    """

    def __init__(
        self,
        catalog: CadenzaCatalog,
        capability: EngineCapabilitySpec = ENGINE_CAPABILITY,
        example_library: Optional[List["ExamplePlan"]] = None,
    ) -> None:
        self._catalog = catalog
        self._capability = capability
        self._example_library = example_library or []

    # ── Public API ────────────────────────────────────────────────────────────

    def system_prompt(self) -> str:
        """Build the static system prompt (node types + operators)."""
        parts = [
            "You are a data pipeline planner for a tabular data processing engine.",
            "Given a natural language intent and table schemas, output a single JSON plan.",
            "Output ONLY the JSON object — no explanation, no markdown, no code fences.",
            "",
            "## Output format",
            _PLAN_SCHEMA,
            "",
            "## Node types",
            self._node_reference(),
            "",
        ]

        ops_section = self._operator_reference()
        if ops_section:
            parts += ["## Available CATALOG operators", ops_section, ""]

        if self._example_library:
            parts += ["## Example plans", self._example_reference(), ""]

        parts += [
            "## Rules",
            "- Every plan must start with at least one SCAN node.",
            "- Only reference columns that exist in the upstream schema at that point.",
            "- Every CATALOG node 'name' must match an operator listed above.",
            "- CATALOG uses 'params' (not 'bind'/'op_params'). "
            "Column references use {\"col\": \"column_name\"}, literals are plain values.",
            "  Example: \"params\": {\"input\": {\"col\": \"text\"}, \"labels\": [\"A\", \"B\"]}",
            "- Node ids must be unique strings (e.g. 'n0', 'n1', ...).",
            "- 'output' must be the id of the last node.",
            "- FILTER is for exact/literal predicates only (numeric comparisons, substring match).",
            "  For semantic/fuzzy/meaning-based tasks (sentiment, classification, similarity, "
            "relevance, topic detection), you MUST use a CATALOG operator instead.",
            "- When the intent requires understanding meaning, always plan: "
            "SCAN → CATALOG(appropriate operator) → FILTER on the operator's output column.",
            "- Choose the most direct operator for the task. Read each operator's description "
            "to find the one whose purpose best matches the intent. "
            "Prefer an operator that solves the task in one step over one that requires "
            "inventing intermediate categories or labels.",
            "- When the intent describes a CRITERION for filtering or matching rows, "
            "you MUST choose an operator that has a 'query' parameter so the criterion "
            "can be passed to it. Operators WITHOUT a 'query' parameter (e.g. similarity/"
            "scoring operators) measure inherent text-pair relationships and CANNOT "
            "incorporate the task's criterion — they will produce context-free scores "
            "that ignore the intent.",
            "- Every CATALOG node MUST include 'output_prefix' (a short unique string ending "
            "in '_'). Output columns become prefix+output_name. "
            "Example: output_prefix='cls_' + output 'label' → column 'cls_label'. "
            "Downstream FILTER/MAP/PROJECT must reference the prefixed column names. "
            "This prevents column name collisions when multiple CATALOG nodes are used.",
            "- FILTER 'where' must use '==' for equality (not '='). "
            "Example: where: \"label == 'positive'\" (correct), "
            "where: \"label = 'positive'\" (incorrect).",
            "- FILTER 'where' supports: (1) arithmetic comparisons (score > 0.5), "
            "(2) a SINGLE function call (contains, isin), "
            "(3) boolean column reference (relevant == True). "
            "Do NOT combine multiple function calls with AND/OR in a single FILTER. "
            "Instead, use separate FILTER nodes or a MAP node to compute a boolean column.",
        ]

        return "\n".join(parts)

    def user_prompt(
        self,
        intent: str,
        table_schemas: Dict[str, List[str]],
        prior_errors: Optional[List[ValidationError]] = None,
        prior_plans: Optional[List["Plan"]] = None,
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> str:
        """Build the user prompt for one planning attempt.

        Args:
            intent        : natural language task description.
            table_schemas : {table_name: [col1, col2, ...]}
            prior_errors  : ValidationErrors from the previous attempt (retry only).
            prior_plans   : Previously accepted seed plans (for diversity).
            data_samples  : {table_name: DataFrame} — small sample rows per table.
        """
        parts = [
            "## Tables",
            self._format_schemas(table_schemas, data_samples),
            "",
            f"## Intent\n{intent.strip()}",
        ]

        if prior_plans:
            used_ops = set()
            for p in prior_plans:
                for n in p.nodes:
                    if n.op == "CATALOG" and hasattr(n, "name"):
                        used_ops.add(n.name)
            parts += [
                "",
                "## Previously generated plans — use a DIFFERENT CATALOG operator:",
            ]
            for i, p in enumerate(prior_plans, 1):
                ops = " → ".join(
                    f"{n.op}({n.name})" if hasattr(n, "name") and n.op == "CATALOG" else n.op
                    for n in p.nodes
                )
                parts.append(f"  Plan {i}: {ops}")
            if used_ops:
                parts.append(f"  Already used operators: {sorted(used_ops)}")
                parts.append(f"  Do NOT reuse these. Pick a different CATALOG operator.")
            parts.append("")

        if prior_errors:
            parts += ["", "## Errors in your previous plan — fix these:"]
            for e in prior_errors:
                parts.append(f"  - node \"{e.node_id}\" ({e.error_code}): {e.detail}")
            parts.append("")
            parts.append("Output a corrected plan.")

        return "\n".join(parts)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _node_reference(self) -> str:
        """Auto-generate node type reference from ENGINE_CAPABILITY."""
        lines: List[str] = []
        for cap in self._capability.nodes:
            lines.append(f"### {cap.op}")
            lines.append(cap.description)
            if cap.syntax_rules:
                lines.append("Syntax:")
                for rule in cap.syntax_rules:
                    lines.append(f"  - {rule}")
            if cap.valid_examples:
                lines.append("Examples:")
                for ex in cap.valid_examples[:2]:  # cap at 2 to keep prompt short
                    lines.append(f"  {ex}")
            if cap.invalid_examples:
                lines.append("Invalid (do NOT do this):")
                for ex in cap.invalid_examples[:1]:
                    lines.append(f"  {ex}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def _operator_reference(self) -> str:
        """Auto-generate CATALOG operator reference from catalog.logical_ops."""
        if not self._catalog.logical_ops:
            return ""
        lines: List[str] = []
        for name in sorted(self._catalog.logical_ops):
            d = self._catalog.logical_ops[name].llm_dict()
            lines.append(f"### {name}  [{d['op_type']}]")
            lines.append(d["description"])
            # Unified params: bindings as {"col": "..."} + const_params as literals
            params_doc: Dict[str, str] = {}
            for slot, dtype in d.get("bindings", {}).items():
                params_doc[slot] = f'{dtype} (required) — use {{"col": "<column>"}}'
            for pname, pspec in d.get("const_params", {}).items():
                desc = pspec.get("description", "") if isinstance(pspec, dict) else ""
                params_doc[pname] = desc or "literal"
            if params_doc:
                lines.append(f"  params   : {json.dumps(params_doc)}")
            lines.append(f"  outputs  : {[c['name'] for c in d['outputs']]}")
            lines.append("")
        return "\n".join(lines).rstrip()

    def _example_reference(self) -> str:
        """Format the example library for inclusion in the system prompt."""
        blocks: List[str] = []
        for ex in self._example_library:
            blocks.append(ex.to_prompt_block())
            blocks.append("")
        return "\n".join(blocks).rstrip()

    def _format_schemas(
        self,
        table_schemas: Dict[str, List[str]],
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> str:
        registry = SamplePolicyRegistry.default()
        lines: List[str] = []
        for table, cols in table_schemas.items():
            lines.append(f"  {table}: [{', '.join(cols)}]")
            if data_samples and table in data_samples:
                sample_df = data_samples[table]
                if not sample_df.empty:
                    lines.append("  Sample rows:")
                    for row_idx in range(len(sample_df)):
                        cells: List[str] = []
                        for col in cols:
                            if col not in sample_df.columns:
                                continue
                            val = sample_df[col].iloc[row_idx]
                            dtype = self._infer_dtype(val)
                            rendered = registry.render(dtype, val)
                            cells.append(f"{col}: {rendered}")
                        lines.append(f"    Row {row_idx + 1}: {{{', '.join(cells)}}}")
        return "\n".join(lines)

    @staticmethod
    def _infer_dtype(value: object) -> str:
        """Infer a DType string from a Python value for policy matching."""
        if value is None:
            return "string"
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, int):
            return "int"
        if isinstance(value, float):
            return "float"
        if isinstance(value, (bytes, bytearray)):
            return "image"
        # PIL Image
        if hasattr(value, "size") and hasattr(value, "mode"):
            return "image"
        if isinstance(value, str):
            return "string"
        return "any"
