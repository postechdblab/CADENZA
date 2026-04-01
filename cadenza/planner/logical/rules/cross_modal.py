"""
planner/logical/rules/cross_modal.py
────────────────────────────────────────
CrossModalProxyRule — approximate rule that replaces a non-text CATALOG
operator with a cheaper text proxy by inserting a modality conversion step.

  Apply_t_img(r) ≈ Apply_t_txt(Apply_c(r))

  BEFORE:  ... → nA(CATALOG, name="OpImageCls", bind={"image": img_col})
  AFTER:   ... → nC(CATALOG, name="OpImageCap", bind={"image": img_col})
              → nA(CATALOG, name="OpTextCls",   bind={"input": "caption"})

Conversion operators used:
  - Image → Text:  OpImageCap (captioning, MAP)
  - Audio → Text:  OpAudioASR (transcription, FLAT_MAP)

This is a semantic (approximate) rule — marked is_exact = False.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List

from cadenza.common.logical import CatalogNode, Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.base import TransformRule

if TYPE_CHECKING:
    from cadenza.catalog.catalog import CadenzaCatalog


@dataclass(frozen=True)
class _ProxySpec:
    """How to proxy a non-text operator via modality conversion."""

    conversion_op: str       # Conversion operator (e.g., "OpImageCap")
    proxy_op: str            # Text proxy operator (e.g., "OpTextCls")
    conv_output_col: str     # Output column from conversion (e.g., "caption")
    proxy_bind_slot: str     # Proxy operator's input slot (e.g., "input")
    conv_bind_slot: str      # Conversion operator's input slot (e.g., "image")
    conv_params: Dict[str, Any] = field(default_factory=dict)


# Proxy table: source operator → conversion + text proxy
_PROXY_TABLE: Dict[str, _ProxySpec] = {
    # Image → Caption → Text classification
    "OpImageCls": _ProxySpec(
        conversion_op="OpImageCap",
        proxy_op="OpTextCls",
        conv_output_col="caption",
        proxy_bind_slot="input",
        conv_bind_slot="image",
    ),
    # Audio → ASR → Text classification
    "OpAudioCls": _ProxySpec(
        conversion_op="OpAudioASR",
        proxy_op="OpTextCls",
        conv_output_col="text",
        proxy_bind_slot="input",
        conv_bind_slot="audio",
        conv_params={"lang": "auto"},
    ),
    # Audio → ASR → Text sentiment
    "OpAudioSenti": _ProxySpec(
        conversion_op="OpAudioASR",
        proxy_op="OpTextSenti",
        conv_output_col="text",
        proxy_bind_slot="input",
        conv_bind_slot="audio",
        conv_params={"lang": "auto"},
    ),
}


class CrossModalProxyRule(TransformRule):
    """Replace non-text CATALOG operators with conversion + text proxy.

    This generates an approximate alternative plan where a heavy vision/audio
    model is replaced by a cheaper text pipeline:
      1. Convert modality (captioning / OCR / ASR)
      2. Apply text-domain operator on the converted output
    """

    is_exact = False

    def applicable_nodes(
        self,
        plan: Plan,
        oracle: ColumnOracle,
        catalog: "CadenzaCatalog",
    ) -> List[str]:
        result = []
        for node in plan.nodes:
            if node.op != "CATALOG":
                continue
            if node.name not in _PROXY_TABLE:
                continue
            spec = _PROXY_TABLE[node.name]
            # Both conversion and proxy ops must be registered in catalog
            if spec.conversion_op not in catalog.logical_ops:
                continue
            if spec.proxy_op not in catalog.logical_ops:
                continue
            result.append(node.id)
        return result

    def apply(
        self,
        plan: Plan,
        node_id: str,
        catalog: "CadenzaCatalog",
        oracle: ColumnOracle,
    ) -> Plan:
        id_map = plan.to_id_map()
        orig = id_map[node_id]  # original non-text CATALOG node
        spec = _PROXY_TABLE[orig.name]

        # Source column: from resolved params or legacy bind
        resolved = orig.resolved_params()
        source_col = None
        for slot, expr in resolved.items():
            if isinstance(expr, dict) and "col" in expr:
                source_col = expr["col"]
                break
        if source_col is None:
            source_col = next(iter(orig.bind.values()), "image")

        # 1. Conversion node (e.g., OpImageCap: image → caption)
        conv_id = f"{node_id}_conv"
        conv_params: Dict[str, Any] = {spec.conv_bind_slot: {"col": source_col}}
        conv_params.update(spec.conv_params)
        conv_node = CatalogNode(
            id=conv_id,
            name=spec.conversion_op,
            input=orig.input,
            params=conv_params,
            output_prefix=f"{conv_id}_",
        )

        # 2. Text proxy node — reuses original node_id so downstream refs work
        # Carry over literal params that the proxy op also accepts
        proxy_params: Dict[str, Any] = {}
        proxy_op_spec = catalog.logical_ops.get(spec.proxy_op)
        orig_literals = {k: v for k, v in resolved.items()
                         if not (isinstance(v, dict) and ("col" in v or "fn" in v))}
        if proxy_op_spec:
            for k, v in orig_literals.items():
                if k in proxy_op_spec.const_params:
                    proxy_params[k] = v

        # Conversion output column is prefixed: {conv_id}_{output_col}
        prefixed_conv_col = f"{conv_id}_{spec.conv_output_col}"
        proxy_params[spec.proxy_bind_slot] = {"col": prefixed_conv_col}
        proxy_node = CatalogNode(
            id=node_id,
            name=spec.proxy_op,
            input=conv_id,
            params=proxy_params,
            output_prefix=orig.output_prefix,
        )

        # 3. Build new plan: replace original node with conv + proxy
        new_nodes: List = []
        for n in plan.nodes:
            if n.id == node_id:
                new_nodes.append(conv_node)
                new_nodes.append(proxy_node)
            else:
                new_nodes.append(n)

        return Plan(version=plan.version, nodes=new_nodes, output=plan.output)
