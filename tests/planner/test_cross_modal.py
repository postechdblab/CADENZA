"""
T-CM-*: CrossModalProxyRule tests.
"""
from __future__ import annotations

from cadenza.catalog.catalog import (
    CadenzaCatalog,
    CategoricalParamSpec,
    ColumnSpec,
    LogicalOpSpec,
    StringListParamSpec,
)
from cadenza.common.logical import Plan
from cadenza.execution.oracle import ColumnOracle
from cadenza.planner.logical.rules.cross_modal import CrossModalProxyRule

_SCHEMAS = {"data": ["id", "img", "audio_path"]}


def _plan(nodes_json, output):
    return Plan.model_validate({
        "version": "cadenza_plan_v1",
        "nodes": nodes_json,
        "output": output,
    })


def _cat_image() -> CadenzaCatalog:
    """Catalog with OpImageCls, OpImageCap, OpTextCls."""
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpImageCls",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description="Image classification.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
        const_params={
            "labels": StringListParamSpec(description="Classification labels."),
        },
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpImageCap",
        op_type="MAP",
        modality="image",
        category="GENERATIVE",
        description="Image captioning.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="caption", dtype="string")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Text classification.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
        const_params={
            "labels": StringListParamSpec(description="Classification labels."),
        },
    ))
    return cat


def _cat_audio() -> CadenzaCatalog:
    """Catalog with OpAudioCls, OpAudioASR, OpTextCls."""
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpAudioCls",
        op_type="MAP",
        modality="audio",
        category="ATTRIBUTIVE",
        description="Audio classification.",
        bindings={"audio": "audio"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpAudioASR",
        op_type="FLAT_MAP",
        modality="audio",
        category="STRUCTURAL",
        description="Automatic speech recognition.",
        bindings={"audio": "audio"},
        outputs=[ColumnSpec(name="text", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
        const_params={
            "lang": CategoricalParamSpec(
                choices=["auto", "en", "ko"],
                description="Language.",
            ),
        },
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Text classification.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
        const_params={
            "labels": StringListParamSpec(description="Classification labels."),
        },
    ))
    return cat


def _cat_audio_senti() -> CadenzaCatalog:
    """Catalog with OpAudioSenti, OpAudioASR, OpTextSenti."""
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpAudioSenti",
        op_type="MAP",
        modality="audio",
        category="ATTRIBUTIVE",
        description="Speech emotion recognition.",
        bindings={"audio": "audio"},
        outputs=[ColumnSpec(name="emotion", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpAudioASR",
        op_type="FLAT_MAP",
        modality="audio",
        category="STRUCTURAL",
        description="ASR.",
        bindings={"audio": "audio"},
        outputs=[ColumnSpec(name="text", dtype="string")],
        const_params={
            "lang": CategoricalParamSpec(choices=["auto", "en"], description="Lang."),
        },
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpTextSenti",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Sentiment analysis.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="polarity", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
        const_params={
            "granularity": CategoricalParamSpec(
                choices=["binary", "trinary"],
                description="Granularity.",
            ),
        },
    ))
    return cat


def _image_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpImageCls",
         "input": "n0", "params": {"image": {"col": "img"}, "labels": ["cat", "dog"]},
         "output_prefix": "cls_"},
    ], "n1")


def _audio_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpAudioCls",
         "input": "n0", "params": {"audio": {"col": "audio_path"}}, "output_prefix": "cls_"},
    ], "n1")


def _audio_senti_plan():
    return _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpAudioSenti",
         "input": "n0", "params": {"audio": {"col": "audio_path"}}, "output_prefix": "senti_"},
    ], "n1")


# ── T-CM-01: applicable for image op with proxy mapping ──────────────────────

def test_cm01_applicable_for_image_cls():
    cat = _cat_image()
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert "n1" in rule.applicable_nodes(plan, oracle, cat)


# ── T-CM-02: applicable for audio op with proxy mapping ──────────────────────

def test_cm02_applicable_for_audio_cls():
    cat = _cat_audio()
    plan = _audio_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert "n1" in rule.applicable_nodes(plan, oracle, cat)


# ── T-CM-03: not applicable when conversion op missing from catalog ──────────

def test_cm03_not_applicable_without_conversion_op():
    cat = CadenzaCatalog()
    # Register source and proxy but NOT conversion (no OpImageCap)
    cat.register_logical(LogicalOpSpec(
        name="OpImageCls", op_type="MAP", modality="image",
        category="ATTRIBUTIVE", description="Img cls.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls", op_type="MAP", modality="text",
        category="ATTRIBUTIVE", description="Txt cls.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


# ── T-CM-04: not applicable when proxy op missing from catalog ───────────────

def test_cm04_not_applicable_without_proxy_op():
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpImageCls", op_type="MAP", modality="image",
        category="ATTRIBUTIVE", description="Img cls.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpImageCap", op_type="MAP", modality="image",
        category="GENERATIVE", description="Caption.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="caption", dtype="string")],
    ))
    # No OpTextCls
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


# ── T-CM-05: not applicable for text ops (no proxy needed) ───────────────────

def test_cm05_not_applicable_for_text_op():
    cat = _cat_image()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpTextCls",
         "input": "n0", "params": {"input": {"col": "id"}}, "output_prefix": "cls_"},
    ], "n1")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert rule.applicable_nodes(plan, oracle, cat) == []


# ── T-CM-06: apply inserts conversion + proxy nodes ──────────────────────────

def test_cm06_apply_inserts_conversion_and_proxy():
    cat = _cat_image()
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    id_map = new_plan.to_id_map()

    # Conversion node inserted with output_prefix
    assert "n1_conv" in id_map
    conv = id_map["n1_conv"]
    assert conv.op == "CATALOG"
    assert conv.name == "OpImageCap"
    conv_resolved = conv.resolved_params()
    assert conv_resolved["image"] == {"col": "img"}
    assert conv.input == "n0"
    assert conv.output_prefix == "n1_conv_"

    # Proxy node replaces original (same id), binds to prefixed conversion output
    proxy = id_map["n1"]
    assert proxy.op == "CATALOG"
    assert proxy.name == "OpTextCls"
    proxy_resolved = proxy.resolved_params()
    assert proxy_resolved["input"] == {"col": "n1_conv_caption"}
    assert proxy.input == "n1_conv"


# ── T-CM-07: params carried over when proxy accepts them ─────────────────────

def test_cm07_params_carried_over():
    cat = _cat_image()
    plan = _image_plan()  # OpImageCls with labels=["cat", "dog"]
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    proxy = new_plan.to_id_map()["n1"]
    # labels param should be carried to OpTextCls (in resolved params)
    assert proxy.resolved_params().get("labels") == ["cat", "dog"]


# ── T-CM-08: params NOT carried over when proxy doesn't accept them ──────────

def test_cm08_unknown_params_not_carried():
    cat = _cat_image()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpImageCls",
         "input": "n0", "params": {"image": {"col": "img"}, "labels": ["a"], "unknown_param": 42},
         "output_prefix": "cls_"},
    ], "n1")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    proxy = new_plan.to_id_map()["n1"]
    resolved = proxy.resolved_params()
    assert "labels" in resolved
    assert "unknown_param" not in resolved


# ── T-CM-09: audio ASR proxy sets conv_params ────────────────────────────────

def test_cm09_audio_proxy_sets_conversion_params():
    cat = _cat_audio()
    plan = _audio_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    conv = new_plan.to_id_map()["n1_conv"]
    assert conv.name == "OpAudioASR"
    assert conv.resolved_params().get("lang") == "auto"


# ── T-CM-10: output node id unchanged (downstream refs preserved) ────────────

def test_cm10_output_id_preserved():
    cat = _cat_image()
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    assert new_plan.output == "n1"


# ── T-CM-11: all node ids unique ─────────────────────────────────────────────

def test_cm11_unique_node_ids():
    cat = _cat_image()
    plan = _image_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    ids = [n.id for n in new_plan.nodes]
    assert len(ids) == len(set(ids))


# ── T-CM-12: output_prefix preserved on proxy node ──────────────────────────

def test_cm12_output_prefix_preserved():
    cat = _cat_image()
    plan = _plan([
        {"id": "n0", "op": "SCAN", "table": "data"},
        {"id": "n1", "op": "CATALOG", "name": "OpImageCls",
         "input": "n0", "params": {"image": {"col": "img"}, "labels": ["a"]},
         "output_prefix": "cls_"},
    ], "n1")
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    new_plan = rule.apply(plan, "n1", cat, oracle)
    proxy = new_plan.to_id_map()["n1"]
    assert proxy.output_prefix == "cls_"


# ── T-CM-13: audio sentiment proxy (OpAudioSenti → OpAudioASR + OpTextSenti) ─

def test_cm13_audio_senti_proxy():
    cat = _cat_audio_senti()
    plan = _audio_senti_plan()
    oracle = ColumnOracle(plan, _SCHEMAS, cat)
    rule = CrossModalProxyRule()
    assert "n1" in rule.applicable_nodes(plan, oracle, cat)

    new_plan = rule.apply(plan, "n1", cat, oracle)
    id_map = new_plan.to_id_map()

    conv = id_map["n1_conv"]
    assert conv.name == "OpAudioASR"
    assert conv.resolved_params()["audio"] == {"col": "audio_path"}
    assert conv.output_prefix == "n1_conv_"

    proxy = id_map["n1"]
    assert proxy.name == "OpTextSenti"
    assert proxy.resolved_params()["input"] == {"col": "n1_conv_text"}


# ── T-CM-14: enumerator integration — cross-modal generates variant ──────────

def test_cm14_enumerator_generates_cross_modal_variant():
    from cadenza.planner.logical.enumerator import RuleEnumerator

    cat = _cat_image()
    plan = _image_plan()
    enumerator = RuleEnumerator(cat, rules=[CrossModalProxyRule()])
    result = enumerator.enumerate(plan, _SCHEMAS)

    # [original, cross-modal variant]
    assert len(result) == 2
    # Original unchanged
    assert result[0].to_id_map()["n1"].name == "OpImageCls"
    # Variant has proxy
    assert result[1].to_id_map()["n1"].name == "OpTextCls"
    assert "n1_conv" in result[1].to_id_map()
