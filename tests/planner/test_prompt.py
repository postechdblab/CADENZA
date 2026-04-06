"""
T-PB-*: PromptBuilder tests.
"""
from __future__ import annotations

import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec
from cadenza.execution.capability import ENGINE_CAPABILITY
from cadenza.planner.logical.prompt import PromptBuilder
from cadenza.execution.plan_validator import ValidationError


@pytest.fixture
def empty_catalog() -> CadenzaCatalog:
    return CadenzaCatalog()


@pytest.fixture
def catalog_with_op() -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Classify text into labels.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    return cat


@pytest.fixture
def builder(empty_catalog) -> PromptBuilder:
    return PromptBuilder(empty_catalog)


@pytest.fixture
def builder_with_op(catalog_with_op) -> PromptBuilder:
    return PromptBuilder(catalog_with_op)


# ── T-PB-01: system prompt contains all node op names ─────────────────────────

def test_system_prompt_contains_all_ops(builder):
    system = builder.system_prompt()
    for cap in ENGINE_CAPABILITY.nodes:
        assert cap.op in system, f"Missing op: {cap.op}"


# ── T-PB-02: system prompt contains catalog operator names ────────────────────

def test_system_prompt_contains_operator_name(builder_with_op):
    system = builder_with_op.system_prompt()
    assert "OpTextCls" in system


def test_system_prompt_no_operators_section_when_empty(builder):
    system = builder.system_prompt()
    assert "## Available CATALOG operators" not in system


def test_system_prompt_contains_operator_description(builder_with_op):
    system = builder_with_op.system_prompt()
    assert "Classify text into labels" in system


# ── T-PB-03: user prompt contains table schema columns ───────────────────────

def test_user_prompt_contains_table_name(builder):
    user = builder.user_prompt("find docs", {"docs": ["id", "text", "score"]})
    assert "docs" in user


def test_user_prompt_contains_column_names(builder):
    user = builder.user_prompt("find docs", {"docs": ["id", "text", "score"]})
    assert "id" in user
    assert "text" in user
    assert "score" in user


def test_user_prompt_multiple_tables(builder):
    schemas = {"docs": ["id", "text"], "meta": ["id", "tag"]}
    user = builder.user_prompt("join docs with meta", schemas)
    assert "docs" in user
    assert "meta" in user
    assert "tag" in user


# ── T-PB-04: user prompt contains the intent string ──────────────────────────

def test_user_prompt_contains_intent(builder):
    intent = "find documents about machine learning"
    user = builder.user_prompt(intent, {"docs": ["id", "text"]})
    assert intent in user


def test_user_prompt_intent_whitespace_stripped(builder):
    intent = "  find top 5  "
    user = builder.user_prompt(intent, {"docs": ["id", "score"]})
    assert "find top 5" in user


# ── T-PB-05: retry prompt contains prior ValidationError details ──────────────

def test_user_prompt_retry_contains_error_code(builder):
    errors = [ValidationError(
        stage=2, node_id="n1", error_code="MISSING_COLUMN",
        detail="Column 'ghost' not found. Available: ['id', 'text']",
    )]
    user = builder.user_prompt("find docs", {"docs": ["id", "text"]}, prior_errors=errors)
    assert "MISSING_COLUMN" in user
    assert "ghost" in user


def test_user_prompt_retry_contains_node_id(builder):
    errors = [ValidationError(
        stage=3, node_id="n2", error_code="UNKNOWN_OPERATOR",
        detail="Operator 'BadOp' is not registered.",
    )]
    user = builder.user_prompt("classify", {"docs": ["id", "text"]}, prior_errors=errors)
    assert "n2" in user


def test_user_prompt_no_prior_errors_no_retry_section(builder):
    user = builder.user_prompt("find docs", {"docs": ["id"]}, prior_errors=None)
    assert "Errors" not in user
    assert "corrected" not in user


def test_user_prompt_multiple_errors_all_listed(builder):
    errors = [
        ValidationError(stage=2, node_id="n1", error_code="MISSING_COLUMN", detail="col 'a' missing"),
        ValidationError(stage=2, node_id="n2", error_code="MISSING_COLUMN", detail="col 'b' missing"),
    ]
    user = builder.user_prompt("find", {"docs": ["id"]}, prior_errors=errors)
    assert "col 'a' missing" in user
    assert "col 'b' missing" in user


# ── T-PB-06: prior_plans section for diversity ──────────────────────────────

def test_user_prompt_prior_reasonings_included(builder):
    """When prior_reasonings is provided, the prompt contains the diversity section."""
    user = builder.user_prompt(
        "find docs", {"docs": ["id", "text"]},
        prior_reasonings=["Measured text similarity directly."],
    )
    assert "Previous approaches" in user
    assert "different" in user.lower()
    assert "Measured text similarity directly." in user


def test_user_prompt_no_prior_reasonings_no_diversity_section(builder):
    """Without prior_reasonings, the diversity section is absent."""
    user = builder.user_prompt("find docs", {"docs": ["id", "text"]}, prior_reasonings=None)
    assert "Previous approaches" not in user


# ── T-PB-07: data_samples rendering ─────────────────────────────────────────

def test_user_prompt_data_samples_rendered(builder):
    """When data_samples is provided, sample rows appear in the prompt."""
    import pandas as pd
    samples = {"docs": pd.DataFrame({"id": [1, 2], "text": ["hello", "world"]})}
    user = builder.user_prompt("find docs", {"docs": ["id", "text"]}, data_samples=samples)
    assert "Sample rows:" in user
    assert "Row 1:" in user
    assert "hello" in user


def test_user_prompt_data_samples_long_text_truncated(builder):
    """Long text values are truncated with a tag."""
    import pandas as pd
    long_text = "<p>" + "x" * 200 + "</p>"
    samples = {"docs": pd.DataFrame({"id": [1], "text": [long_text]})}
    user = builder.user_prompt("find docs", {"docs": ["id", "text"]}, data_samples=samples)
    assert "..." in user
    assert "[HTML]" in user
    assert "chars" in user


def test_user_prompt_data_samples_image_column(builder):
    """Image columns render as metadata, not raw data."""
    import pandas as pd
    samples = {"imgs": pd.DataFrame({"id": [1], "photo": [b"\x89PNG" + b"\x00" * 500]})}
    user = builder.user_prompt("find images", {"imgs": ["id", "photo"]}, data_samples=samples)
    assert "[IMAGE" in user
    # Raw bytes must NOT appear
    assert "\\x89" not in user


def test_user_prompt_no_data_samples_no_sample_section(builder):
    """Without data_samples, no sample rows appear."""
    user = builder.user_prompt("find docs", {"docs": ["id", "text"]}, data_samples=None)
    assert "Sample rows:" not in user


# ── T-PB-08: modality-based operator filtering ─────────────────────────────


@pytest.fixture
def multimodal_catalog() -> CadenzaCatalog:
    """Catalog with one operator per modality: text, image, audio."""
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Classify text into labels.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpImageCls",
        op_type="MAP",
        modality="image",
        category="ATTRIBUTIVE",
        description="Classify image content.",
        bindings={"image": "image"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    cat.register_logical(LogicalOpSpec(
        name="OpAudioCls",
        op_type="MAP",
        modality="audio",
        category="ATTRIBUTIVE",
        description="Classify audio content.",
        bindings={"audio": "audio"},
        outputs=[ColumnSpec(name="label", dtype="string")],
    ))
    return cat


@pytest.fixture
def multimodal_builder(multimodal_catalog) -> PromptBuilder:
    return PromptBuilder(multimodal_catalog)


def test_modality_filter_text_only(multimodal_builder):
    """Text-only data → only text operators in system prompt."""
    import pandas as pd
    samples = {"docs": pd.DataFrame({"id": [1], "text": ["hello"]})}
    system = multimodal_builder.system_prompt(data_samples=samples)
    assert "OpTextCls" in system
    assert "OpImageCls" not in system
    assert "OpAudioCls" not in system


def test_modality_filter_with_image(multimodal_builder):
    """Image data present → text + image operators."""
    import pandas as pd
    samples = {"imgs": pd.DataFrame({"id": [1], "photo": [b"\x89PNG\x00"]})}
    system = multimodal_builder.system_prompt(data_samples=samples)
    assert "OpTextCls" in system
    assert "OpImageCls" in system
    assert "OpAudioCls" not in system


def test_modality_filter_no_samples_shows_all(multimodal_builder):
    """No data_samples → all operators shown (no filtering)."""
    system = multimodal_builder.system_prompt(data_samples=None)
    assert "OpTextCls" in system
    assert "OpImageCls" in system
    assert "OpAudioCls" in system


def test_modality_filter_empty_samples_shows_all(multimodal_builder):
    """Empty data_samples dict → all operators shown."""
    system = multimodal_builder.system_prompt(data_samples={})
    assert "OpTextCls" in system
    assert "OpImageCls" in system
    assert "OpAudioCls" in system
