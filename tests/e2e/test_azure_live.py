"""
T-E2E-LIVE — End-to-end tests using a real Azure OpenAI LLM.

These tests exercise the full Cadenza pipeline (LogicalPlanner → RuleEnumerator
→ PhysicalPlanner → CadenzaEngine with catalog operators) against a live Azure
OpenAI deployment.

The ``direct_exec_threshold`` is set to 0 so that sem_filter / sem_map /
sem_join always go through the full planning + catalog operator pipeline
instead of the direct-LLM shortcut.

Run conditions:
    - Requires ``azure`` marker: ``pytest -m azure``
    - Skipped automatically when Azure credentials are unavailable.
    - Excluded by default: ``pytest -m "not azure"`` (or just ``pytest``).

Usage:
    pytest tests/e2e/test_azure_live.py -v -m azure
"""
from __future__ import annotations

import pytest

# ── Skip-gate: bail early if Azure is unreachable ─────────────────────────────

def _azure_available() -> bool:
    """Return True only when we can acquire an Azure AD token."""
    try:
        from cadenza.adapters.azure import azure_common_config
        azure_common_config()
        return True
    except Exception:
        return False


_SKIP_REASON = "Azure OpenAI credentials not available"
pytestmark = [
    pytest.mark.azure,
    pytest.mark.skipif(not _azure_available(), reason=_SKIP_REASON),
]


# ── Imports (only evaluated when the skip-gate passes) ────────────────────────

import pandas as pd

from cadenza.adapters.azure import AzureOpenAIChatAdapter, azure_common_config
from cadenza.adapters.registry import ClientRegistry
from cadenza.catalog.catalog import CADENZA_CATALOG
from cadenza.catalog.operators import register_all_operators
from cadenza.common.config import CadenzaConfig, CommonConfig, LogicalConfig
from cadenza.orchestrator import CadenzaOrchestrator
from cadenza.resource.resource_manager import ResourceManager
from openai import AzureOpenAI


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def llm_adapter() -> AzureOpenAIChatAdapter:
    config = azure_common_config()
    client = AzureOpenAI(**config)
    return AzureOpenAIChatAdapter(model="gpt-4o-mini", client=client)


@pytest.fixture(scope="module")
def live_config(llm_adapter) -> CadenzaConfig:
    """CadenzaConfig with direct_exec DISABLED — forces full pipeline."""
    return CadenzaConfig(
        common=CommonConfig(
            direct_exec_threshold=0,
            direct_exec_model=llm_adapter,
        ),
        logical=LogicalConfig(
            planning_model=llm_adapter,
            n_loops=3,
        ),
    )


@pytest.fixture(scope="module")
def resource_manager(llm_adapter) -> ResourceManager:
    """ResourceManager with Azure LLM bridged as TextGeneration.default."""
    registry = ClientRegistry()
    registry.register_llm("gpt-4o-mini", llm_adapter)
    return ResourceManager(registry=registry, auto_discover=False)


@pytest.fixture(scope="module")
def orchestrator(live_config, resource_manager) -> CadenzaOrchestrator:
    """Orchestrator with full catalog operators + real Azure LLM."""
    import copy
    catalog = copy.deepcopy(CADENZA_CATALOG)
    register_all_operators(catalog)
    return CadenzaOrchestrator(catalog=catalog, config=live_config, rm=resource_manager)


# ── Test data ─────────────────────────────────────────────────────────────────

REVIEWS = pd.DataFrame({
    "id": [1, 2, 3, 4, 5, 6],
    "text": [
        "Battery dies by noon, terrible.",
        "Amazing camera quality, love the photos.",
        "Phone overheats and battery drains fast.",
        "Sleek design, very comfortable to hold.",
        "Battery lasted only 2 hours after full charge.",
        "Great screen resolution and color accuracy.",
    ],
})

PRODUCTS = pd.DataFrame({
    "product": ["Laptop A", "Laptop B", "Laptop C"],
    "description": [
        "Lightweight ultrabook with 20-hour battery and 4K display.",
        "Gaming laptop with RTX 4090 and RGB keyboard.",
        "Budget Chromebook for students with 8-hour battery.",
    ],
})

TICKETS = pd.DataFrame({
    "ticket_id": [101, 102, 103],
    "issue": [
        "Screen flickering on the new laptop model.",
        "Battery swelling reported after 6 months.",
        "Keyboard keys sticking on budget model.",
    ],
})


# ── T-E2E-LIVE-01: sem_filter (full pipeline) ───────────────────────────────

def test_live_sem_filter(orchestrator):
    """Full pipeline: LLM plans → catalog operator executes → correct filter."""
    filtered, stats = orchestrator.sem_filter(
        "keep only reviews that complain about battery life",
        REVIEWS,
    )
    filtered_ids = set(filtered["id"].tolist())
    # Rows 1, 3, 5 are battery complaints
    assert len(filtered) >= 2, f"Too few rows filtered: {len(filtered)}"
    assert len(filtered) <= 5, f"Too many rows kept: {len(filtered)}"
    # At least one true battery complaint should be present
    battery_ids = {1, 3, 5}
    assert len(filtered_ids & battery_ids) >= 1, f"No battery rows found: {filtered_ids}"
    # Stats should show pipeline stages (not direct_exec)
    assert "direct_exec" not in stats or stats.get("direct_exec") is not True


# ── T-E2E-LIVE-02: sem_map (full pipeline) ──────────────────────────────────

def test_live_sem_map(orchestrator):
    """Full pipeline: LLM plans → catalog operator executes → sentiment labels."""
    mapped, stats = orchestrator.sem_map(
        "classify the sentiment as positive or negative",
        REVIEWS,
        suffix="_sentiment",
    )
    assert "_sentiment" in mapped.columns
    assert len(mapped) == len(REVIEWS)
    # At least some should have valid labels
    sentiments = [str(s).lower() for s in mapped["_sentiment"].tolist()]
    has_label = sum(1 for s in sentiments if "positive" in s or "negative" in s)
    assert has_label >= 3, f"Too few valid labels: {sentiments}"


# ── T-E2E-LIVE-03: sem_extract (always direct LLM) ──────────────────────────

def test_live_sem_extract(orchestrator):
    """sem_extract always uses direct LLM — verify structured output."""
    result, stats = orchestrator.sem_extract(
        PRODUCTS,
        input_cols=["description"],
        output_cols={
            "target_audience": "who is this product for",
            "key_feature": "the most notable feature",
        },
    )
    assert "target_audience" in result.columns
    assert "key_feature" in result.columns
    assert len(result) == len(PRODUCTS)
    non_null = result["key_feature"].dropna()
    assert len(non_null) >= 2, f"Too many null extractions: {result['key_feature'].tolist()}"


# ── T-E2E-LIVE-04: sem_agg (always direct LLM) ─────────────────────────────

def test_live_sem_agg(orchestrator):
    """sem_agg always uses direct LLM — verify summarization quality."""
    result, stats = orchestrator.sem_agg(
        "summarize the main complaints and praises",
        REVIEWS,
        cols=["text"],
        suffix="_summary",
    )
    assert "_summary" in result.columns
    assert len(result) == 1
    summary = result["_summary"].iloc[0]
    assert isinstance(summary, str)
    assert len(summary) > 20, f"Summary too short: {summary}"


# ── T-E2E-LIVE-05: sem_topk (always direct LLM) ────────────────────────────

def test_live_sem_topk(orchestrator):
    """sem_topk always uses direct LLM — verify ranking quality."""
    result, stats = orchestrator.sem_topk(
        "which reviews express the most dissatisfaction",
        REVIEWS,
        k=2,
        cols=["text"],
    )
    assert len(result) == 2
    top_ids = set(result["id"].tolist())
    battery_ids = {1, 3, 5}
    overlap = top_ids & battery_ids
    assert len(overlap) >= 1, f"Expected negative reviews, got ids {top_ids}"


# ── T-E2E-LIVE-06: sem_join (full pipeline via sem_filter) ──────────────────

def test_live_sem_join(orchestrator, live_config):
    """Full pipeline: sem_join internally calls sem_filter through pipeline."""
    joined, stats = orchestrator.sem_join(
        PRODUCTS,
        TICKETS,
        "match products to support tickets that could be about them",
        left_on_map={"description": "description"},
        right_on_map={"issue": "issue"},
        cadenza_config=live_config,
    )
    assert len(joined) >= 1, "Expected at least one match"
    assert "product:left" in joined.columns or "product" in joined.columns


# ── T-E2E-LIVE-07: adapter generate directly ─────────────────────────────────

def test_live_adapter_generate(llm_adapter):
    """Raw adapter.generate() returns coherent output."""
    from cadenza.adapters.types import Message
    messages = [
        Message(role="user", content="Reply with exactly one word: the capital of France."),
    ]
    result = llm_adapter.generate([messages])
    assert len(result.outputs) == 1
    assert "paris" in result.outputs[0].lower()
    assert result.usage.total_tokens > 0


# ── T-E2E-LIVE-08: adapter batch generate ────────────────────────────────────

def test_live_adapter_batch(llm_adapter):
    """Batch generate processes multiple prompts correctly."""
    from cadenza.adapters.types import Message
    batch = [
        [Message(role="user", content="What is 2+3? Reply with just the number.")],
        [Message(role="user", content="What is 10-4? Reply with just the number.")],
    ]
    result = llm_adapter.generate(batch)
    assert len(result.outputs) == 2
    assert "5" in result.outputs[0]
    assert "6" in result.outputs[1]
    assert result.usage.requests == 2
