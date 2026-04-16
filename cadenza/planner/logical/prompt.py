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
from typing import TYPE_CHECKING, Dict, List, Optional, Set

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

    def system_prompt(
        self,
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> str:
        """Build the static system prompt (node types + operators).

        Args:
            data_samples: If provided, used to detect input modalities and
                          restrict the operator reference to relevant modalities.
        """
        parts = [
            "You are a data pipeline planner for a tabular data processing engine.",
            "Given a natural language intent and table schemas, output a JSON object.",
            "Output ONLY the JSON object — no explanation, no markdown, no code fences.",
            "",
            "## Output format",
            '{"reasoning": "<one sentence: your approach assumption>", "plan": <plan_object>}',
            "",
            "Plan object format:",
            _PLAN_SCHEMA,
            "",
            "## Node types",
            self._node_reference(),
            "",
        ]

        allowed_modalities = self._detect_modalities(data_samples)
        ops_section = self._operator_reference(allowed_modalities)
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
            "- FILTER 'where' uses an expression tree (not a string). "
            "Column refs: {\"col\": \"name\"}. Comparisons: {\"fn\": \"eq\", \"args\": [{\"col\": \"label\"}, \"CAT\"]}. "
            "Boolean: {\"fn\": \"eq\", \"args\": [{\"col\": \"relevant\"}, true]}. "
            "Score threshold: {\"fn\": \"gt\", \"args\": [{\"col\": \"score\"}, {\"tune\": \"t\"}]} with tune dict. "
            "Logical: {\"fn\": \"and\", \"args\": [expr1, expr2]}.",
        ]

        return "\n".join(parts)

    def user_prompt(
        self,
        intent: str,
        table_schemas: Dict[str, List[str]],
        prior_errors: Optional[List[ValidationError]] = None,
        prior_reasonings: Optional[List[str]] = None,
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> str:
        """Build the user prompt for one planning attempt.

        Args:
            intent           : natural language task description.
            table_schemas    : {table_name: [col1, col2, ...]}
            prior_errors     : ValidationErrors from the previous attempt (retry only).
            prior_reasonings : Reasoning summaries from previous seeds (for diversity).
            data_samples     : {table_name: DataFrame} — small sample rows per table.
        """
        parts = [
            "## Tables",
            self._format_schemas(table_schemas, data_samples),
            "",
            f"## Intent\n{intent.strip()}",
        ]

        if prior_reasonings:
            parts += [
                "",
                "## IMPORTANT — Previous approaches already tried:",
            ]
            for i, r in enumerate(prior_reasonings, 1):
                parts.append(f'  {i}. "{r}"')
            parts += [
                "",
                "  Decompose the intent into different implicit reasoning steps.",
                "  Using a different operator name with the same reasoning approach does NOT count.",
                "",
            ]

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

    def _detect_modalities(
        self,
        data_samples: Optional[Dict[str, "pd.DataFrame"]] = None,
    ) -> Optional[Set[str]]:
        """Detect input data modalities from sample rows.

        Returns a set of allowed operator modalities, or None to allow all.
        Text is always included since cross-modal conversion is always possible.
        """
        if not data_samples:
            return None  # no samples → show all operators

        modalities: Set[str] = {"text"}  # text is always available
        for df in data_samples.values():
            if df.empty:
                continue
            for col in df.columns:
                # Check pandas dtype name first (e.g. LOTUS ImageArray → "ImageDtype")
                dtype_name = str(df[col].dtype).lower()
                if "image" in dtype_name:
                    modalities.add("image")
                    continue
                if "audio" in dtype_name:
                    modalities.add("audio")
                    continue
                # Fall back to value-level inference
                val = df[col].iloc[0]
                dtype = self._infer_dtype(val)
                if dtype == "image":
                    modalities.add("image")
                elif dtype == "audio":
                    modalities.add("audio")
        return modalities

    def _operator_reference(
        self,
        allowed_modalities: Optional[Set[str]] = None,
    ) -> str:
        """Auto-generate CATALOG operator reference from catalog.logical_ops.

        Args:
            allowed_modalities: If provided, only include operators whose
                                modality is in this set.
        """
        if not self._catalog.logical_ops:
            return ""
        lines: List[str] = []
        for name in sorted(self._catalog.logical_ops):
            spec = self._catalog.logical_ops[name]
            if allowed_modalities is not None and spec.modality not in allowed_modalities:
                continue
            d = spec.llm_dict()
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
            # Detect image file paths (e.g. LOTUS ImageArray stores paths as strings)
            lower = value.lower()
            if lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp")):
                return "image"
            return "string"
        return "any"
