"""
Fixtures for planner tests.

real_lm / real_catalog fixtures are only used by @pytest.mark.slow tests.
They are skipped automatically when --slow is not passed.
"""
from __future__ import annotations

import pytest

from cadenza.catalog.catalog import CadenzaCatalog, ColumnSpec, LogicalOpSpec


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: real-LLM behavioral tests (opt-in)")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow", default=False):
        skip = pytest.mark.skip(reason="Pass --slow to run behavioral LLM tests")
        for item in items:
            if item.get_closest_marker("slow"):
                item.add_marker(skip)


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true", default=False,
                     help="Run slow behavioral tests that call a real LLM")


@pytest.fixture
def real_catalog() -> CadenzaCatalog:
    return CadenzaCatalog()


@pytest.fixture
def catalog_with_cls() -> CadenzaCatalog:
    cat = CadenzaCatalog()
    cat.register_logical(LogicalOpSpec(
        name="OpTextCls",
        op_type="MAP",
        modality="text",
        category="ATTRIBUTIVE",
        description="Classify text into one of the provided labels.",
        bindings={"input": "string"},
        outputs=[ColumnSpec(name="label", dtype="string"),
                 ColumnSpec(name="score", dtype="float")],
    ))
    return cat


@pytest.fixture
def real_lm():
    """Real LLM adapter. Requires ANTHROPIC_API_KEY in environment."""
    try:
        import anthropic
    except ImportError:
        pytest.skip("anthropic package not installed")

    import os
    if not os.environ.get("ANTHROPIC_API_KEY"):
        pytest.skip("ANTHROPIC_API_KEY not set")

    client = anthropic.Anthropic()

    class _AnthropicAdapter:
        def complete(self, system: str, user: str) -> str:
            msg = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2048,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return msg.content[0].text

    return _AnthropicAdapter()
