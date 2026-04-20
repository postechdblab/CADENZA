from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import json
from cadenza.common.params import ConstParamSpec, CategoricalParamSpec, StringParamSpec, StringListParamSpec, TunableParamSpec, FloatParamSpec, IntParamSpec
import os
import ast
import hashlib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


# ---------------------------
# 1) Shared tiny specs
# ---------------------------

DType = Literal[
    "string", "int", "float", "bool",
    "any", "image", "bbox", "point", "vector", "audio"
]

UPPER_SNAKE = "UPPER_SNAKE_CASE"

@dataclass(frozen=True)
class ColumnSpec:
    """
    Output column schema + VALUE CONTRACT (domain/format/style).
    """
    name: str
    dtype: DType
    description: Optional[str] = None

    # For categorical stability
    enum: Optional[List[str]] = None                     # fixed domain
    enum_from_param: Optional[str] = None                # domain comes from a const param (e.g., labels)
    enum_by_param: Optional[Dict[str, List[str]]] = None # domain depends on a const param value (e.g., granularity)

    # For numeric stability
    range: Optional[Tuple[float, float]] = None          # e.g., score in (0,1)

    # For structured types
    fmt: Optional[str] = None                            # e.g., bbox xyxy normalized

    # For string normalization expectations
    style: Optional[str] = None                          # e.g., UPPER_SNAKE_CASE


# ---------------------------
# 2) Logical / Physical specs
# ---------------------------

LogicalOpType = Literal["MAP", "FLAT_MAP"]
Modality = Literal["text", "image", "audio"]
Category = Literal["STRUCTURAL", "ATTRIBUTIVE", "ASSOCIATIVE", "GENERATIVE", "LATENT"]

@dataclass
class LogicalOpSpec:
    """
    Logical operator spec shown to LLM.
    - op_type: MAP vs FLAT_MAP (LLM should copy this)
    - bindings: required input slots and their dtypes (slot -> dtype)
    - outputs: columns emitted + value contracts (enum/range/format/style)
    - const_params: constant parameters accepted by this operator
    - decomposable: True → DecomposableExtractionRule may split input into chunks
    """
    name: str
    op_type: LogicalOpType
    modality: Modality
    category: Category
    description: str
    bindings: Dict[str, DType]
    outputs: List[ColumnSpec]
    const_params: Dict[str, ConstParamSpec] = field(default_factory=dict)
    decomposable: bool = False
    symbolic_mode: Literal["score", "binary", "none"] = "none"

    def llm_dict(self) -> Dict[str, Any]:
        def param_to_dict(p: ConstParamSpec) -> Dict[str, Any]:
            d = {"type": p.type}
            if isinstance(p, CategoricalParamSpec):
                d["choices"] = p.choices
                if p.description: d["description"] = p.description
                if p.style: d["style"] = p.style
            elif isinstance(p, StringParamSpec):
                if p.pattern is not None: d["pattern"] = p.pattern
                if p.description: d["description"] = p.description
            elif isinstance(p, StringListParamSpec):
                if p.item_pattern is not None: d["item_pattern"] = p.item_pattern
                if p.max_items is not None: d["max_items"] = p.max_items
                if p.description: d["description"] = p.description
                if p.style: d["style"] = p.style
            return d

        def col_to_dict(c: ColumnSpec) -> Dict[str, Any]:
            d: Dict[str, Any] = {"name": c.name, "dtype": c.dtype}
            if c.description: d["description"] = c.description
            if c.enum is not None: d["enum"] = c.enum
            if c.enum_from_param is not None: d["enum_from_param"] = c.enum_from_param
            if c.enum_by_param is not None: d["enum_by_param"] = c.enum_by_param
            if c.range is not None: d["range"] = [c.range[0], c.range[1]]
            if c.fmt is not None: d["format"] = c.fmt
            if c.style is not None: d["style"] = c.style
            return d

        return {
            "name": self.name,
            "op_type": self.op_type,
            "modality": self.modality,
            "category": self.category,
            "description": self.description,
            "bindings": self.bindings,
            "outputs": [col_to_dict(c) for c in self.outputs],
            "const_params": {k: param_to_dict(v) for k, v in self.const_params.items()},
        }


@dataclass
class PhysicalImplSpec:
    impl_id: str
    logical_name: str
    backend: str
    # operator: new-style PhysicalOperator instance (preferred)
    # kernel_code: legacy string-code fallback (deprecated, will be removed)
    operator: Optional[Any] = None   # cadenza.catalog.physical_operator.PhysicalOperator
    kernel_code: str = ""            # deprecated — use operator instead
    param_space: Dict[str, TunableParamSpec] = field(default_factory=dict)
    default_param_values: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        def tunable_to_dict(p: TunableParamSpec) -> Dict[str, Any]:
            if isinstance(p, FloatParamSpec):
                return {"type": "float", "low": p.low, "high": p.high}
            return {"type": "int", "low": p.low, "high": p.high, "step": p.step}

        return {
            "impl_id": self.impl_id,
            "logical_name": self.logical_name,
            "backend": self.backend,
            "has_operator": self.operator is not None,
            "param_space": {k: tunable_to_dict(v) for k, v in self.param_space.items()},
            "default_param_values": self.default_param_values,
        }


# ---------------------------
# 3) Catalog container
# ---------------------------

@dataclass
class CadenzaCatalog:
    version: str = "cadenza_catalog_v1"

    logical_ops: Dict[str, LogicalOpSpec] = field(default_factory=dict)
    physical_impls: Dict[str, List[PhysicalImplSpec]] = field(default_factory=dict)

    def register_logical(self, spec: LogicalOpSpec) -> None:
        if spec.name in self.logical_ops:
            raise ValueError(f"Duplicate logical op name: {spec.name}")
        self.logical_ops[spec.name] = spec

    def register_physical(self, impl: PhysicalImplSpec) -> None:
        self.physical_impls.setdefault(impl.logical_name, []).append(impl)

    def get_operator(self, logical_name: str):
        """Return the PhysicalOperator for a logical op, or None if not registered.

        Prefers operator-based impls (backend='cascade') over legacy kernel_code impls.
        """
        impls = self.physical_impls.get(logical_name, [])
        for impl in impls:
            if impl.operator is not None:
                return impl.operator
        return None

    def load_physical_artifacts_manifest(
        self,
        manifest_path: Union[str, os.PathLike],
        *,
        artifacts_root: Optional[Union[str, os.PathLike]] = None,
        strict: bool = False,
        strict_hash: bool = False,
        prefer_py: bool = True,
    ) -> Tuple[int, int]:
        """Load physical impls from a manifest.json file (deprecated).

        .. deprecated::
            Use ``catalog.operators.register_all_operators(catalog)`` instead.
            This method will be removed in a future release.
        """
        import warnings
        warnings.warn(
            "load_physical_artifacts_manifest() is deprecated. "
            "Use cadenza.catalog.operators.register_all_operators(catalog) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        manifest_path = Path(manifest_path)
        base_dir = Path(artifacts_root) if artifacts_root is not None else manifest_path.parent

        def _read_text(p: Path) -> str:
            return p.read_text(encoding="utf-8")

        def _sha256_hex(s: str) -> str:
            return hashlib.sha256(s.encode("utf-8")).hexdigest()

        def _extract_kernel_from_py(py_text: str) -> Optional[str]:
            # Prefer KERNEL_CODE = r"""..."""
            try:
                tree = ast.parse(py_text)
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        for tgt in node.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == "KERNEL_CODE":
                                try:
                                    val = ast.literal_eval(node.value)
                                    if isinstance(val, str) and val.strip():
                                        return val
                                except Exception:
                                    pass
            except Exception:
                pass

            # Fallback: treat whole file as kernel if it defines execute()
            if "def execute" in py_text:
                return py_text
            return None

        def _resolve(rel: Optional[str]) -> Optional[Path]:
            if not rel or not isinstance(rel, str):
                return None
            p = Path(rel)
            return p if p.is_absolute() else (base_dir / p)

        def _load_json_meta(json_path: Optional[Path]) -> Dict[str, Any]:
            if json_path is None:
                return {}
            if not json_path.exists():
                raise FileNotFoundError(f"json meta not found: {json_path}")
            obj = json.loads(_read_text(json_path))
            return obj if isinstance(obj, dict) else {}

        def _parse_param_space(raw: Any) -> Dict[str, TunableParamSpec]:
            if not isinstance(raw, dict):
                return {}
            out: Dict[str, TunableParamSpec] = {}
            for name, spec in raw.items():
                if not isinstance(spec, dict):
                    continue
                t = spec.get("type")
                if t == "float":
                    try:
                        out[name] = FloatParamSpec(low=float(spec["low"]), high=float(spec["high"]))
                    except Exception:
                        continue
                elif t == "int":
                    try:
                        step = spec.get("step", 1)
                        out[name] = IntParamSpec(low=int(spec["low"]), high=int(spec["high"]), step=int(step))
                    except Exception:
                        continue
            return out

        # ---- read manifest
        root = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(root, dict):
            raise ValueError("manifest must be a JSON object")

        artifact_version = root.get("artifact_version")
        if artifact_version and artifact_version != "cadenza_catalog_artifacts_v1":
            msg = f"Unexpected artifact_version={artifact_version}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        catalog_version = root.get("catalog_version")
        if catalog_version and catalog_version != self.version:
            msg = f"Catalog version mismatch: manifest={catalog_version} vs catalog={self.version}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        impls = root.get("impls")
        if not isinstance(impls, list):
            raise ValueError("manifest missing 'impls' list")

        n_loaded, n_errors = 0, 0
        seen_impl_ids: set[str] = set()

        for i, e in enumerate(impls):
            try:
                if not isinstance(e, dict):
                    raise ValueError("impl entry must be an object")

                impl_id = e.get("impl_id")
                logical_name = e.get("logical_name")
                backend = e.get("backend")

                if not isinstance(impl_id, str) or not impl_id.strip():
                    raise ValueError("missing impl_id")
                if not isinstance(logical_name, str) or not logical_name.strip():
                    raise ValueError("missing logical_name")
                if not isinstance(backend, str) or not backend.strip():
                    raise ValueError("missing backend")

                if impl_id in seen_impl_ids:
                    raise ValueError(f"duplicate impl_id in manifest: {impl_id}")
                seen_impl_ids.add(impl_id)

                if strict and logical_name not in self.logical_ops:
                    raise ValueError(f"unknown logical op: {logical_name}")

                py_path = _resolve(e.get("path_py"))
                json_path = _resolve(e.get("path_json"))

                meta = _load_json_meta(json_path) if json_path is not None else {}

                # --- kernel_code
                kernel_code: Optional[str] = None

                if prefer_py and py_path is not None:
                    if not py_path.exists():
                        raise FileNotFoundError(f"py not found: {py_path}")
                    py_text = _read_text(py_path)
                    kernel_code = _extract_kernel_from_py(py_text)

                if kernel_code is None:
                    # fallback: try json meta
                    kc = meta.get("kernel_code")
                    if isinstance(kc, str) and kc.strip():
                        kernel_code = kc

                if kernel_code is None:
                    raise ValueError("cannot load kernel_code (no usable path_py KERNEL_CODE/execute(), and no json.kernel_code)")

                # --- optional sha check (kernel_code 기준)
                expected_sha = e.get("code_sha256")
                if isinstance(expected_sha, str) and expected_sha.strip():
                    got_sha = _sha256_hex(kernel_code)
                    if got_sha != expected_sha:
                        msg = f"kernel sha256 mismatch for {impl_id}: expected={expected_sha} got={got_sha}"
                        if strict_hash:
                            raise ValueError(msg)
                        logger.warning(msg)

                # --- params from json meta (if present)
                param_space = _parse_param_space(
                    meta.get("param_space") or meta.get("tunable_param_space") or meta.get("params") or {}
                )
                default_vals = meta.get("default_param_values") or meta.get("defaults") or meta.get("default_params") or {}
                if not isinstance(default_vals, dict):
                    default_vals = {}

                # Register
                self.register_physical(PhysicalImplSpec(
                    impl_id=impl_id,
                    logical_name=logical_name,
                    backend=backend,
                    kernel_code=kernel_code,
                    param_space=param_space,
                    default_param_values=default_vals,
                ))
                n_loaded += 1

            except Exception as ex:
                n_errors += 1
                if strict:
                    raise
                logger.error(f"Artifacts manifest load failed (entry#{i}): {type(ex).__name__}: {ex}")

        return n_loaded, n_errors


    def export_llm_friendly(self) -> Dict[str, Any]:
        ops = [self.logical_ops[k].llm_dict() for k in sorted(self.logical_ops.keys())]
        return {
            "version": self.version,
            "conventions": {
                "column_naming": "lower_snake_case",
                "score_range": [0.0, 1.0],
                "bbox_format": "xyxy_norm_0_1",
                "point_format": "xy_norm_0_1",
                "note": "For catalog operators, copy op_type/bindings/const_params as-is. Outputs are guaranteed by the operator.",
            },
            "logical_ops": ops,
        }

    def export_llm_friendly_json(self) -> str:
        return json.dumps(self.export_llm_friendly(), ensure_ascii=False, indent=2)

# ---------------------------
# 5) Default logical op specs (28 ops)
# ---------------------------

def build_default_catalog() -> CadenzaCatalog:
    cat = CadenzaCatalog()

    SCORE = ColumnSpec(
        name="score", dtype="float",
        description="Confidence score in [0,1].",
        range=(0.0, 1.0),
    )

    # ============================================================
    # TEXT (17)
    # ============================================================

    # --- Structural (FLAT_MAP) ---
    cat.register_logical(LogicalOpSpec(
        name="OpTextSplit",
        op_type="FLAT_MAP",
        modality="text",
        category="STRUCTURAL",
        description="Splits text into ordered segments (sentences/headers/etc). Emits one row per segment.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("seg_idx", "int", description="0-based segment index."),
            ColumnSpec("content", "string", description="Segment text."),
        ],
        const_params={
            "strategy": CategoricalParamSpec(
                choices=["auto", "char", "token", "sentence", "markdown_header"],
                description="Segmentation strategy.",
                style=None
            )
        }
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextOutline",
        op_type="FLAT_MAP",
        modality="text",
        category="STRUCTURAL",
        description="Extracts hierarchical outline. Emits one row per section.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("sec_idx", "int", description="0-based section index."),
            ColumnSpec("parent_idx", "int", description="Parent section index; use -1 if none."),
            ColumnSpec("level", "int", description="Outline level (1..)."),
            ColumnSpec("title", "string", description="Section title text."),
            ColumnSpec("content", "string", description="Section body text."),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextTable",
        op_type="FLAT_MAP",
        modality="text",
        category="STRUCTURAL",
        description="Extracts tables. Emits one row per cell.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("tab_idx", "int", description="0-based table index."),
            ColumnSpec("row_idx", "int", description="0-based row index."),
            ColumnSpec("col_name", "string", description="Column header name."),
            ColumnSpec("cell_text", "string", description="Cell content as text."),
        ],
    ))

    # --- Attributive ---
    cat.register_logical(LogicalOpSpec(
        name="OpTextNER",
        op_type="FLAT_MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description=(
            "Open-vocabulary named entity recognition. "
            "Detects entity mentions of user-specified types. "
            "Emits one row per entity mention."
        ),
        bindings={"input": "string"},
        outputs=[
            ColumnSpec(
                "entity_type", "string",
                description="Entity class label (one of `labels`).",
                enum_from_param="labels",
                style=UPPER_SNAKE,
            ),
            ColumnSpec("mention_text", "string", description="Mention text span (plain text)."),
            SCORE,
        ],
        const_params={
            "labels": StringListParamSpec(
                item_pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$",
                max_items=20,
                description=(
                    "Entity type labels to detect (e.g. ['PERSON', 'ORGANIZATION', 'LOCATION']). "
                    "Supports any domain-specific types (e.g. 'DRUG', 'DISEASE', 'GENE')."
                ),
            ),
        },
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Assigns each text to one of N predefined categories (top-1). Best when the task requires distinguishing between multiple named classes. Output label is exactly one of const param labels (case-sensitive, no normalization).",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec(
                "label", "string",
                description="Predicted label (must be one of `labels`).",
                enum_from_param="labels"
            ),
            SCORE,
        ],
        const_params={
            "labels": StringListParamSpec(
                item_pattern=r"(?i)^(?!(?:OTHER|OTHERS|ETC|MISC|UNKNOWN|NONE)(?:$|_))(?!(?:NOT|NO|NON|WITHOUT)(?:$|_))[A-Za-z0-9_]{1,64}$",
                max_items=8,
                description=(
                    "Candidate labels for zero-shot/NLI classification. "
                    "You MAY provide a single label (size=1) if that is sufficient. "
                    "HARD RULE: Do NOT include any fallback/catch-all label (OTHER/ETC/MISC/UNKNOWN/NONE) "
                    "and do NOT use negated labels. Use only content-specific labels"
                )
            ),
        },
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextSenti",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Sentiment polarity (single output per input). Polarity is canonical UPPER_SNAKE_CASE.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec(
                "polarity", "string",
                description="Polarity label.",
                enum_by_param={
                    "binary":  ["POSITIVE", "NEGATIVE"],
                    "trinary": ["POSITIVE", "NEUTRAL", "NEGATIVE"],
                    "stars5":  ["1", "2", "3", "4", "5"],
                },
                style=UPPER_SNAKE,
            ),
            SCORE,
        ],
        const_params={
            "granularity": CategoricalParamSpec(
                choices=["binary", "trinary", "stars5"],
                description="Defines polarity domain: binary/trinary/stars5.",
                style=None,
            )
        },
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextQA",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Question answering over text (single answer). Evidence is plain text (no indices).",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("answer", "string", description="Answer text."),
            ColumnSpec("evidence_text", "string", description="Supporting evidence snippet (plain text)."),
            SCORE,
        ],
        const_params={
            "question": StringParamSpec(description="Question to answer for each input text.")
        }
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextClaim",
        op_type="FLAT_MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Extracts claims and verifies them. Emits one row per detected claim (text spans only).",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("claim_text", "string", description="Claim text span (plain text)."),
            ColumnSpec(
                "verdict", "string",
                description="Verification verdict.",
                enum=["SUPPORTED", "REFUTED", "NOT_ENOUGH_EVIDENCE"],
                style=UPPER_SNAKE,
            ),
            ColumnSpec("evidence_text", "string", description="Evidence snippet (plain text)."),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextRelEx",
        op_type="FLAT_MAP",
        modality="text",
        category="ASSOCIATIVE",
        description="Relation extraction. Emits one row per (subject, predicate, object) triple.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("subject", "string", description="Subject mention text."),
            ColumnSpec("predicate", "string", description="Predicate (canonicalized).", style=UPPER_SNAKE),
            ColumnSpec("object", "string", description="Object mention text."),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextEvent",
        op_type="FLAT_MAP",
        modality="text",
        category="ASSOCIATIVE",
        description="Event extraction. Emits one row per role-argument binding.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("event_idx", "int", description="0-based event frame index."),
            ColumnSpec("event_type", "string", description="Event type label.", style=UPPER_SNAKE),
            ColumnSpec("role", "string", description="Role label.", style=UPPER_SNAKE),
            ColumnSpec("argument", "string", description="Argument text."),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextNLI",
        op_type="MAP",
        modality="text",
        category="ASSOCIATIVE",
        description="Natural language inference over a text pair (single label).",
        bindings={"left": "string", "right": "string"},
        outputs=[
            ColumnSpec(
                "label", "string",
                description="NLI label.",
                enum=["ENTAILMENT", "CONTRADICTION", "NEUTRAL"],
                style=UPPER_SNAKE,
            ),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextRelevance",
        op_type="MAP",
        modality="text",
        category="ASSOCIATIVE",
        description=(
            "Binary relevance judgment: does each text match a natural-language criterion? "
            "Returns true/false per row. Best when the task is keep-or-discard based on meaning "
            "(e.g. filtering, selecting, checking a condition)."
        ),
        bindings={"input": "string"},
        const_params={
            "query": StringParamSpec(
                description="Natural language criterion to judge relevance against.",
            ),
        },
        outputs=[
            ColumnSpec(
                "relevant", "bool",
                description="Whether the text is relevant to the query.",
            ),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextCoref",
        op_type="FLAT_MAP",
        modality="text",
        category="ASSOCIATIVE",
        description="Coreference clustering. Emits one row per mention assigned to a cluster.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("cluster_idx", "int", description="0-based cluster index."),
            ColumnSpec("mention_text", "string", description="Mention text span (plain text)."),
            ColumnSpec("span_text", "string", description="Optional longer span/context (plain text)."),
        ],
    ))

    # OpTextPairScore removed — use OpTextSim for pair scoring
    # or OpTextRelevance with query={"col": "..."} for criterion-based matching.

    # --- Generative ---
    cat.register_logical(LogicalOpSpec(
        name="OpTextSum",
        op_type="MAP",
        modality="text",
        category="GENERATIVE",
        description="Summarizes the input text.",
        bindings={"input": "string"},
        outputs=[ColumnSpec("summary", "string", description="Summary text.")],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextTrans",
        op_type="MAP",
        modality="text",
        category="GENERATIVE",
        description="Translates text to a target language.",
        bindings={"input": "string"},
        outputs=[ColumnSpec("translation", "string", description="Translated text.")],
        const_params={
            "target_lang": CategoricalParamSpec(
                choices=["ko", "en", "ja", "zh", "fr", "es", "de"],
                description="Target language code.",
                style=None,
            )
        }
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextRew",
        op_type="MAP",
        modality="text",
        category="GENERATIVE",
        description="Rewrites text following an instruction while preserving meaning.",
        bindings={"input": "string"},
        outputs=[ColumnSpec("content", "string", description="Rewritten text.")],
        const_params={
            "instruction": StringParamSpec(description="Rewrite instruction (polish/simplify/formalize/etc).")
        }
    ))

    # --- Latent ---
    cat.register_logical(LogicalOpSpec(
        name="OpTextEmbed",
        op_type="MAP",
        modality="text",
        category="LATENT",
        description="Embeds text into a vector representation.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("vector", "vector", description="Embedding vector (list of floats).", fmt="float_list")
        ],
    ))

    # --- New text operators (M8) ---
    cat.register_logical(LogicalOpSpec(
        name="OpTextKeyphrase",
        op_type="FLAT_MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Keyphrase extraction. Emits one row per extracted keyphrase.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("keyphrase", "string", description="Extracted keyphrase (text as it appears in the input)."),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextSim",
        op_type="MAP",
        modality="text",
        category="ASSOCIATIVE",
        description=(
            "Text pair similarity score using a domain-agnostic cross-encoder. "
            "Scores the semantic relevance between left and right texts on a [0, 1] scale. "
            "Use for paraphrase detection, duplicate finding, semantic matching, or any "
            "task that requires comparing two texts without an external criterion. "
            "For criterion-based judgment, use OpTextRelevance instead."
        ),
        bindings={"left": "string", "right": "string"},
        outputs=[
            ColumnSpec(
                "score", "float",
                description="Semantic similarity in [0, 1] (1 = identical meaning, 0 = unrelated).",
                range=(0.0, 1.0),
            ),
        ],
        symbolic_mode="score",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextTox",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Toxicity detection. Classifies text as toxic or non-toxic with a category label.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("is_toxic", "bool", description="True if the text is toxic."),
            ColumnSpec(
                "top_label", "string",
                description="Top toxicity category (UPPER_SNAKE_CASE).",
                enum=["TOXIC", "NON_TOXIC"],
                style=UPPER_SNAKE,
            ),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpTextLang",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Language identification. Returns the ISO 639-1 language code of the input text.",
        bindings={"input": "string"},
        outputs=[
            ColumnSpec("language_code", "string", description="ISO 639-1 language code (e.g. 'en', 'fr')."),
            SCORE,
        ],
        symbolic_mode="binary",
    ))

    # ============================================================
    # IMAGE (11)
    # ============================================================

    # --- Structural ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageRegion",
        op_type="FLAT_MAP",
        modality="image",
        category="STRUCTURAL",
        description="Segments image into regions. Emits one row per region.",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("region_idx", "int", description="0-based region index."),
            ColumnSpec("bbox", "bbox", description="Region bbox (normalized).", fmt="xyxy_norm_0_1"),
            ColumnSpec("mask", "image", description="Region mask (image-like)."),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageOCR",
        op_type="FLAT_MAP",
        modality="image",
        category="STRUCTURAL",
        description="OCR. Emits one row per detected text box.",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("bbox", "bbox", description="Text bbox (normalized).", fmt="xyxy_norm_0_1"),
            ColumnSpec("text", "string", description="Recognized text."),
            SCORE,
        ],
    ))

    # --- Attributive ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageCls",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description=(
            "Image classification (top-1). Requires at least 2 concrete, "
            "mutually exclusive labels (e.g. ['CAT', 'DOG', 'CAR']). "
            "Output label is UPPER_SNAKE_CASE and matches one of the provided labels."
        ),
        bindings={"image": "image"},
        outputs=[
            ColumnSpec(
                "label", "string",
                description="Predicted label (UPPER_SNAKE_CASE, one of `labels`).",
                enum_from_param="labels",
                style=UPPER_SNAKE,
            ),
            SCORE,
        ],
        const_params={
            "labels": StringListParamSpec(
                item_pattern=r"(?i)^(?!(?:OTHER|OTHERS|ETC|MISC|UNKNOWN|NONE)(?:$|_))(?!(?:NOT|NO|NON|WITHOUT)(?:$|_))[A-Za-z0-9_]{1,64}$",
                min_items=2,
                max_items=8,
                description=(
                    "Candidate labels for zero-shot classification (minimum 2 required). "
                    "Must be concrete, mutually exclusive category names (e.g. ['CAT', 'DOG', 'BIRD']). "
                    "HARD RULE: Do NOT include fallback labels (OTHER/ETC/MISC/UNKNOWN/NONE) "
                    "and do NOT use negated labels. Single-label classification is meaningless."
                )
            ),
            "label_definitions": StringListParamSpec(
                item_pattern=(
                    r"^(?!(?:OTHER|OTHERS|ETC|MISC|UNKNOWN|NONE)(?:$|_))"
                    r"(?!(?:NOT|NO|NON|WITHOUT)(?:$|_))"
                    r"[A-Za-z0-9_]{1,64}\s*:\s*[^\n]{1,240}$"
                ),
                max_items=8,
                description=(
                    "Per-label natural-language definitions to disambiguate categories in multi-item images."
                    "Each implemention MUST use these definitions to construct prompts for underlying classifiers/LLMs."
                    "Each item must be formatted as 'Label: definition'. "
                    "HARD RULE: 'Label' must match one element of `labels` EXACTLY (case-sensitive). "
                    "These definitions are used only to construct prompts for underlying classifiers/LLMs; "
                    "they do NOT relax the requirement that output `label` must be one of `labels`."
                )
            )
        }
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageObj",
        op_type="FLAT_MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description=(
            "Open-vocabulary object detection. Detects objects of user-specified classes. "
            "Emits one row per detected object."
        ),
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("bbox", "bbox", description="Object bbox (normalized).", fmt="xyxy_norm_0_1"),
            ColumnSpec(
                "label", "string",
                description="Object class label (one of `labels`).",
                enum_from_param="labels",
                style=UPPER_SNAKE,
            ),
            SCORE,
        ],
        const_params={
            "labels": StringListParamSpec(
                item_pattern=r"^[A-Za-z][A-Za-z0-9_ ]{0,63}$",
                max_items=20,
                description=(
                    "Object classes to detect (e.g. ['person', 'car', 'dog']). "
                    "Supports any object category via open-vocabulary detection."
                ),
            ),
        },
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageKeypt",
        op_type="FLAT_MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description="Keypoint detection. Emits one row per keypoint.",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("kpt_idx", "int", description="0-based keypoint index."),
            ColumnSpec("point", "point", description="Keypoint location (normalized).", fmt="xy_norm_0_1"),
            ColumnSpec("label", "string", description="Keypoint label.", style=UPPER_SNAKE),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageVQA",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description="Visual question answering (single answer).",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("answer", "string", description="Answer text."),
            SCORE,
        ],
        const_params={
            "question": StringParamSpec(description="Question to answer for each input image.")
        }
    ))

    # --- Associative ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageSceneRel",
        op_type="FLAT_MAP",
        modality="image",
        category="ASSOCIATIVE",
        description="Scene graph relationships. Emits one row per (subject, predicate, object) triple.",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("subject", "string", description="Subject text label."),
            ColumnSpec("predicate", "string", description="Predicate (canonicalized).", style=UPPER_SNAKE),
            ColumnSpec("object", "string", description="Object text label."),
            SCORE,
        ],
    ))

    # --- Generative ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageCap",
        op_type="MAP",
        modality="image",
        category="GENERATIVE",
        description="Generates an image caption.",
        bindings={"image": "image"},
        outputs=[ColumnSpec("caption", "string", description="Caption text.")],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageEdit",
        op_type="MAP",
        modality="image",
        category="GENERATIVE",
        description="Edits an image given an instruction.",
        bindings={"image": "image"},
        outputs=[ColumnSpec("image", "image", description="Edited image.")],
        const_params={
            "instruction": StringParamSpec(description="Edit instruction (remove background/blur faces/etc).")
        }
    ))

    # --- Latent ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageEmbed",
        op_type="MAP",
        modality="image",
        category="LATENT",
        description="Embeds image into a vector representation.",
        bindings={"image": "image"},
        outputs=[
            ColumnSpec("vector", "vector", description="Embedding vector (list of floats).", fmt="float_list")
        ],
    ))


    # --- New image operators (M8) ---
    cat.register_logical(LogicalOpSpec(
        name="OpImageDepth",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description=(
            "Monocular depth estimation. Returns a relative depth map (larger = farther). "
            "Values are not in physical units — use min/max for normalisation. "
            "Useful for scene understanding, foreground/background separation, and 3D reconstruction."
        ),
        bindings={"input": "image"},
        outputs=[
            ColumnSpec(
                "depth_map", "vector",
                description=(
                    "Flattened row-major depth map (H×W floats). "
                    "Relative scale: values are comparable within one image only."
                ),
                fmt="float_list",
            ),
            ColumnSpec("min_depth", "float", description="Minimum value in depth_map (relative scale).", range=(0.0, 1e6)),
            ColumnSpec("max_depth", "float", description="Maximum value in depth_map (relative scale).", range=(0.0, 1e6)),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageFace",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description="Facial expression recognition. Returns the dominant emotion and confidence score.",
        bindings={"input": "image"},
        outputs=[
            ColumnSpec(
                "emotion", "string",
                description="Dominant facial expression.",
                enum=["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"],
            ),
            SCORE,
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageSim",
        op_type="MAP",
        modality="image",
        category="ASSOCIATIVE",
        description=(
            "Symmetric image-pair semantic similarity. "
            "Both left and right are images; returns CLIP cosine similarity. "
            "Use for near-duplicate detection, visual search, and image clustering."
        ),
        bindings={"left": "image", "right": "image"},
        outputs=[
            ColumnSpec(
                "score", "float",
                description="Semantic similarity in [0, 1] (1 = visually identical, 0 = unrelated).",
                range=(0.0, 1.0),
            ),
        ],
        symbolic_mode="score",
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImagePairMatch",
        op_type="MAP",
        modality="image",
        category="ASSOCIATIVE",
        description=(
            "Pairwise image match under a natural-language condition — a "
            "LAST-RESORT fallback when the predicate cannot be decomposed "
            "into per-image attributes. Given two images (left, right) and a "
            "condition, returns a bool match + confidence score for the pair. "
            "Internally: cheap CLIP image-image similarity as Stage 0, "
            "multimodal-LLM pair judge as Stage 1 fallback. "
            "PREFER decomposition instead: for conditions like 'same X' or "
            "'same X and same Y', run OpImageVQA per side to extract X/Y, "
            "then FILTER on equality — this gives every attribute its own "
            "BO cascade and avoids a strict LLM pair judge rejecting valid "
            "matches. Only fall back to this operator when the condition "
            "genuinely requires holistic pair reasoning that has no atomic "
            "decomposition (e.g. 'these two scenes tell the same story')."
        ),
        bindings={"left": "image", "right": "image"},
        const_params={
            "condition": StringParamSpec(
                description=(
                    "Natural-language predicate that MUST hold for the pair "
                    "to be considered a match (e.g. 'both products are the "
                    "same primary color and from the same brand'). Written "
                    "by the planner from the join instruction."
                )
            ),
        },
        outputs=[
            ColumnSpec(
                "match", "bool",
                description="True iff the pair satisfies the condition.",
            ),
            ColumnSpec(
                "score", "float",
                description="Confidence in the match decision, [0, 1].",
                range=(0.0, 1.0),
            ),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageTextSim",
        op_type="MAP",
        modality="image",
        category="ASSOCIATIVE",
        description=(
            "Cross-modal image-text similarity. "
            "Compares an image directly against a text query and returns a relevance score. "
            "Use for image-text matching, cross-modal retrieval, and image×text semantic join. "
            "Unlike OpImageCls (fixed labels), the query can be a per-row column reference."
        ),
        bindings={"image": "image", "query": "string"},
        outputs=[
            ColumnSpec(
                "score", "float",
                description="Image-text relevance score in [0, 1].",
                range=(0.0, 1.0),
            ),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageConjunctiveFilter",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description=(
            "Compound conjunction of visual boolean predicates. Given an "
            "image and a LIST of natural-language visual predicates, "
            "returns a single continuous score ∈ [0, 1] representing "
            "P(ALL predicates hold | image). Stage 0 runs SigLIP pos/neg "
            "softmax per predicate and takes the minimum across them "
            "(conjunction = weakest link). Stage 1 cascades ambiguous "
            "rows to ONE multimodal LLM call that rates the joint "
            "conjunction — a critical efficiency win over N separate "
            "OpImageBoolPredicate nodes, each with its own cascade (which "
            "can blow LLM cost up ~N× when fallback dominates). "
            "Prefer this over OpImageBoolPredicate × N whenever the "
            "intent is a SINGLE-image filter with 2 or more independent "
            "visual conjuncts (e.g. 'sports shoe AND yellow AND silver', "
            "'red car AND 4 wheels visible'). FILTER downstream is a "
            "single gt(score, {tune: t}) — one BO-tunable threshold for "
            "the whole conjunction. "
            "Scope: visually grounded conjuncts (object, color, material, "
            "visible feature, simple action). For abstract or non-visible "
            "claims in the conjunction, fall back to OpImageVQA."
        ),
        bindings={"image": "image"},
        const_params={
            "predicates": StringListParamSpec(
                description=(
                    "List of natural-language visual predicates to jointly "
                    "evaluate (e.g. ['a pair of sports shoes', 'an item "
                    "with prominent yellow color', 'an item with prominent "
                    "silver color']). Each should describe ONE visible "
                    "attribute."
                ),
            ),
        },
        outputs=[
            ColumnSpec(
                "score", "float",
                description=(
                    "Conjunction confidence in [0, 1] — min of per-"
                    "predicate SigLIP P(holds), or a single LLM rating "
                    "of the joint conjunction when cascaded."
                ),
                range=(0.0, 1.0),
            ),
        ],
    ))

    cat.register_logical(LogicalOpSpec(
        name="OpImageBoolPredicate",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description=(
            "Zero-shot visual boolean predicate via SigLIP pos/neg softmax. "
            "Given an image and a natural-language predicate describing a "
            "VISIBLE attribute, returns P(predicate holds | image) ∈ [0,1]. "
            "Internally compares 'a photo of {predicate}' against 'a photo "
            "that does NOT satisfy {predicate}' and takes the softmax P(pos). "
            "Use as the per-conjunct primitive for conjunctive single-image "
            "filters: intent 'X AND Y AND Z' → emit one OpImageBoolPredicate "
            "per conjunct, then a FILTER with "
            "and(gt(<k>_score, tune_threshold_k), ...). Each threshold is "
            "BO-tunable — BO will learn different cutoffs per attribute. "
            "Scope: visually grounded predicates (object category, color, "
            "material, visible feature, simple action). Do NOT use for "
            "abstract or non-visible claims (e.g. 'expensive item', 'rare "
            "breed', 'formal outfit') — route those through OpImageVQA."
        ),
        bindings={"image": "image", "predicate": "string"},
        const_params={
            "predicate": StringParamSpec(
                description=(
                    "Natural-language description of a single VISIBLE "
                    "attribute to check (e.g., 'a pair of sports shoes', "
                    "'an item with prominent yellow color')."
                ),
            ),
        },
        outputs=[
            ColumnSpec(
                "score", "float",
                description="P(predicate holds | image) in [0, 1].",
                range=(0.0, 1.0),
            ),
        ],
    ))

    # ============================================================
    # AUDIO (5)
    # ============================================================
    cat.register_logical(LogicalOpSpec(
        name="OpAudioASR",
        op_type="FLAT_MAP",
        modality="audio",
        category="STRUCTURAL",
        description="Automatic speech recognition. Emits one row per transcript segment.",
        bindings={"audio": "audio"},
        outputs=[
            ColumnSpec("seg_idx", "int", description="0-based segment index."),
            ColumnSpec("start_sec", "float", description="Segment start time in seconds.", range=(0.0, 1e12)),
            ColumnSpec("end_sec", "float", description="Segment end time in seconds.", range=(0.0, 1e12)),
            ColumnSpec("text", "string", description="Transcript text for this segment."),
            SCORE,
        ],
        const_params={
            "lang": CategoricalParamSpec(
                choices=["auto", "en", "ko", "ja", "zh", "fr", "es", "de"],
                description=(
                    "Source language of the audio. "
                    "'auto' lets the model detect the language automatically (default). "
                    "Specifying the language explicitly improves accuracy and speed."
                ),
                style=None,
            ),
        }
    ))

    # --- Attributive (MAP): audio classification (top-1) ---
    cat.register_logical(LogicalOpSpec(
        name="OpAudioCls",
        op_type="MAP",
        modality="audio",
        category="ATTRIBUTIVE",
        description=(
            "Audio sound classification (top-1) using AudioSet taxonomy. "
            "Returns the dominant sound category from 527 fixed AudioSet classes "
            "(e.g. 'Speech', 'Music', 'Dog', 'Thunderstorm'). "
            "Labels are fixed by the model — cannot be customised. "
            "For speech content analysis, use OpAudioASR instead."
        ),
        bindings={"audio": "audio"},
        outputs=[
            ColumnSpec(
                "label", "string",
                description="Top-1 AudioSet sound category label (as-is from the model).",
            ),
            SCORE,
        ],
    ))

    # --- Associative (FLAT_MAP): audio event detection ---
    cat.register_logical(LogicalOpSpec(
        name="OpAudioEvent",
        op_type="FLAT_MAP",
        modality="audio",
        category="ASSOCIATIVE",
        description="Audio event detection. Emits one row per detected event span.",
        bindings={"audio": "audio"},
        outputs=[
            ColumnSpec("event_type", "string", description="Event type label.", style=UPPER_SNAKE),
            ColumnSpec("start_sec", "float", description="Event start time in seconds.", range=(0.0, 1e12)),
            ColumnSpec("end_sec", "float", description="Event end time in seconds.", range=(0.0, 1e12)),
            SCORE,
        ],
        const_params={
            "event_vocab": CategoricalParamSpec(
                choices=["auto", "general", "meeting", "urban", "music"],
                description="Optional event vocabulary preset (controls canonicalization).",
                style=None,
            )
        }
    ))

    # --- Associative (MAP): audio-text cross-modal similarity ---
    cat.register_logical(LogicalOpSpec(
        name="OpAudioTextSim",
        op_type="MAP",
        modality="audio",
        category="ASSOCIATIVE",
        description=(
            "Cross-modal audio-text similarity. Compares an audio clip against "
            "a text query and returns a continuous relevance score. "
            "Useful for audio-text matching ('does this audio contain elephant sounds?'), "
            "cross-modal retrieval, and semantic join between audio and text tables."
        ),
        bindings={"audio": "audio", "query": "string"},
        outputs=[SCORE],
        symbolic_mode="score",
    ))

    # --- Latent (MAP): audio embedding ---
    cat.register_logical(LogicalOpSpec(
        name="OpAudioEmbed",
        op_type="MAP",
        modality="audio",
        category="LATENT",
        description=(
            "Embeds audio into a 512-dim vector in a joint audio-text space (CLAP). "
            "Useful for audio similarity search, clustering, and cross-modal retrieval."
        ),
        bindings={"audio": "audio"},
        outputs=[
            ColumnSpec("vector", "vector", description="Embedding vector (list of floats).", fmt="float_list")
        ],
    ))

    # --- New audio operator (M8) ---
    cat.register_logical(LogicalOpSpec(
        name="OpAudioSenti",
        op_type="MAP",
        modality="audio",
        category="ATTRIBUTIVE",
        description="Speech emotion recognition. Returns the dominant emotion detected from spoken audio.",
        bindings={"audio": "audio"},
        outputs=[
            ColumnSpec(
                "emotion", "string",
                description="Dominant speech emotion.",
                enum=["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised"],
            ),
            SCORE,
        ],
    ))

    if len(cat.logical_ops) != 44:
        raise ValueError(f"Expected 44 logical ops, got {len(cat.logical_ops)}: {sorted(cat.logical_ops.keys())}")

    return cat


CADENZA_CATALOG = build_default_catalog()
