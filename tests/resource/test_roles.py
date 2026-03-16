"""Tests for ResourceRole + assign_role() + fallback chain.

Follows the same patterns as test_resource_manager.py:
  - Inline adapter stubs (EchoLLMAdapter, EchoEmbAdapter)
  - MockRegistry (duck-typed ClientRegistry)
  - ResourceManager(auto_discover=False) to avoid loading real tools
"""
from __future__ import annotations

import pytest

import cadenza.resource.resource_manager as rm_mod
from cadenza.adapters.types import EmbedResult, GenerateResult, Usage
from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource
from cadenza.resource.resource_manager import (
    ResourceManager,
    ResourceRole,
    set_resource_manager,
)

# ---------------------------------------------------------------------------
# Inline adapter stubs
# ---------------------------------------------------------------------------


class EchoLLMAdapter:
    model = "echo-llm"
    max_batch_size = 4

    def generate(self, batch, **kwargs):
        outputs = [msgs[-1].content for msgs in batch]
        u = Usage(
            prompt_tokens=5,
            completion_tokens=3,
            total_tokens=8,
            cost=0.002,
            requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=u, model=self.model)


class EchoLLMAdapterB:
    """Second LLM — used to simulate a 'strong' model."""

    model = "echo-llm-strong"
    max_batch_size = 4

    def generate(self, batch, **kwargs):
        outputs = [f"strong:{msgs[-1].content}" for msgs in batch]
        u = Usage(
            prompt_tokens=5,
            completion_tokens=3,
            total_tokens=8,
            cost=0.01,
            requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=u, model=self.model)


class EchoEmbAdapter:
    model = "echo-emb"
    max_batch_size = 4

    def embed(self, texts, **kwargs):
        embs = [[1.0] for _ in texts]
        u = Usage(
            prompt_tokens=len(texts),
            total_tokens=len(texts),
            cost=0.001,
            requests=1,
        )
        return EmbedResult(embeddings=embs, usage=u, model=self.model)


class MockRegistry:
    """Minimal duck-typed ClientRegistry for testing."""

    def __init__(self, llms=None, embs=None):
        self._llms = llms or {}
        self._embs = embs or {}

    def llm_names(self):
        return list(self._llms)

    def embedding_names(self):
        return list(self._embs)

    def get_llm(self, name):
        return self._llms[name]

    def get_embedding(self, name):
        return self._embs[name]


# ---------------------------------------------------------------------------
# TestResourceRoleConstants
# ---------------------------------------------------------------------------


class TestResourceRoleConstants:
    def test_all_roles_are_strings(self):
        roles = [
            ResourceRole.STRONG,
            ResourceRole.DEFAULT,
            ResourceRole.FAST,
            ResourceRole.VISION,
            ResourceRole.AUDIO,
            ResourceRole.EMBED,
        ]
        for r in roles:
            assert isinstance(r, str)

    def test_all_roles_use_namespace_prefix(self):
        roles = [
            ResourceRole.STRONG,
            ResourceRole.DEFAULT,
            ResourceRole.FAST,
            ResourceRole.VISION,
            ResourceRole.AUDIO,
            ResourceRole.EMBED,
        ]
        for r in roles:
            assert r.startswith("role::"), f"Expected 'role::' prefix, got {r!r}"

    def test_all_roles_are_unique(self):
        roles = [
            ResourceRole.STRONG,
            ResourceRole.DEFAULT,
            ResourceRole.FAST,
            ResourceRole.VISION,
            ResourceRole.AUDIO,
            ResourceRole.EMBED,
        ]
        assert len(roles) == len(set(roles))


# ---------------------------------------------------------------------------
# TestAssignRole
# ---------------------------------------------------------------------------


class TestAssignRole:
    def _rm_with_llm(self) -> ResourceManager:
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        return ResourceManager(registry=reg, auto_discover=False)

    def test_assign_role_and_get(self):
        rm = self._rm_with_llm()
        rm.assign_role(ResourceRole.STRONG, "my-llm")
        resource = rm.get(ResourceRole.STRONG)
        assert isinstance(resource, LLMAdapterResource)

    def test_assign_role_is_chainable(self):
        reg = MockRegistry(
            llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()}
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        result = (
            rm.assign_role(ResourceRole.DEFAULT, "llm-a")
              .assign_role(ResourceRole.STRONG, "llm-b")
        )
        assert result is rm

    def test_assign_role_override(self):
        reg = MockRegistry(
            llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()}
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign_role(ResourceRole.DEFAULT, "llm-a")
        rm.assign_role(ResourceRole.DEFAULT, "llm-b")  # override
        resource = rm.get(ResourceRole.DEFAULT)
        assert resource._adapter.model == "echo-llm-strong"

    def test_assign_role_to_unknown_resource_raises(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError, match="not registered"):
            rm.assign_role(ResourceRole.DEFAULT, "nonexistent")


# ---------------------------------------------------------------------------
# TestRoleFallbackChain
# ---------------------------------------------------------------------------


class TestRoleFallbackChain:
    """
    Fallback chains:
        role::fast    → role::default → role::strong → KeyError
        role::strong  → role::default → KeyError
        role::vision  → role::default → KeyError
        role::audio   → KeyError  (no fallback)
        role::embed   → KeyError  (no LLM fallback)
    """

    def _rm_with_default(self) -> ResourceManager:
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign_role(ResourceRole.DEFAULT, "my-llm")
        return rm

    def test_fast_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(ResourceRole.FAST) is rm.get(ResourceRole.DEFAULT)

    def test_strong_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(ResourceRole.STRONG) is rm.get(ResourceRole.DEFAULT)

    def test_vision_falls_back_to_default(self):
        rm = self._rm_with_default()
        assert rm.get(ResourceRole.VISION) is rm.get(ResourceRole.DEFAULT)

    def test_strong_does_not_fall_back_to_fast(self):
        """role::strong's fallback is role::default, NOT role::fast.

        Use manual register() (no registry) to avoid auto-assignment of role::default.
        """
        from cadenza.resource.bridges import LLMAdapterResource

        rm = ResourceManager(auto_discover=False)
        rm.register(LLMAdapterResource(EchoLLMAdapter()), tool_name="llm-a")
        rm.assign_role(ResourceRole.FAST, "llm-a")
        # role::strong → tries role::default → not set → KeyError
        with pytest.raises(KeyError):
            rm.get(ResourceRole.STRONG)

    def test_fallback_chain_exhausted_raises_key_error(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError):
            rm.get(ResourceRole.FAST)

    def test_audio_has_no_fallback(self):
        """role::audio must raise KeyError even when role::default is set."""
        rm = self._rm_with_default()
        with pytest.raises(KeyError):
            rm.get(ResourceRole.AUDIO)

    def test_embed_has_no_fallback_to_llm(self):
        """role::embed must raise KeyError even when role::default is set."""
        rm = self._rm_with_default()
        with pytest.raises(KeyError):
            rm.get(ResourceRole.EMBED)

    def test_explicit_role_takes_priority_over_fallback(self):
        """role::fast with explicit assignment should NOT fall back to role::default."""
        reg = MockRegistry(
            llms={"llm-a": EchoLLMAdapter(), "llm-b": EchoLLMAdapterB()}
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign_role(ResourceRole.DEFAULT, "llm-a")
        rm.assign_role(ResourceRole.FAST, "llm-b")
        fast = rm.get(ResourceRole.FAST)
        default = rm.get(ResourceRole.DEFAULT)
        assert fast is not default


# ---------------------------------------------------------------------------
# TestAutoAssignment
# ---------------------------------------------------------------------------


class TestAutoAssignment:
    def test_first_llm_auto_assigned_as_default(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        resource = rm.get(ResourceRole.DEFAULT)
        assert isinstance(resource, LLMAdapterResource)

    def test_first_embedding_auto_assigned_as_embed(self):
        reg = MockRegistry(embs={"my-emb": EchoEmbAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        resource = rm.get(ResourceRole.EMBED)
        assert isinstance(resource, EmbeddingAdapterResource)

    def test_no_llm_registered_role_default_raises(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError):
            rm.get(ResourceRole.DEFAULT)

    def test_multiple_llms_first_becomes_default(self):
        """When multiple LLMs are registered, the first one becomes role::default."""
        reg = MockRegistry(
            llms={
                "llm-first": EchoLLMAdapter(),
                "llm-second": EchoLLMAdapterB(),
            }
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        default_res = rm.get(ResourceRole.DEFAULT)
        first_res = rm.get("llm-first")
        assert default_res is first_res

    def test_explicit_assign_overrides_auto_assignment(self):
        """assign_role() after construction should override the auto-assigned default."""
        reg = MockRegistry(
            llms={
                "llm-a": EchoLLMAdapter(),
                "llm-b": EchoLLMAdapterB(),
            }
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        # Auto: llm-a → role::default; override with llm-b
        rm.assign_role(ResourceRole.DEFAULT, "llm-b")
        default = rm.get(ResourceRole.DEFAULT)
        assert default._adapter.model == "echo-llm-strong"

    def test_exact_name_and_role_coexist(self):
        """Both exact name lookup and role lookup should return the same object."""
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        by_name = rm.get("my-llm")
        by_role = rm.get(ResourceRole.DEFAULT)
        assert by_name is by_role


# ---------------------------------------------------------------------------
# TestSetResourceManagerRoles
# ---------------------------------------------------------------------------


class TestSetResourceManagerRoles:
    def setup_method(self):
        """Reset global CADENZA_RESOURCE_MANAGER before each test."""
        rm_mod.CADENZA_RESOURCE_MANAGER = None

    def teardown_method(self):
        rm_mod.CADENZA_RESOURCE_MANAGER = None

    def test_set_then_kernel_can_get_default(self):
        reg = MockRegistry(llms={"my-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=reg, auto_discover=False)
        set_resource_manager(rm)
        from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER as RM

        result = RM.get(ResourceRole.DEFAULT)
        assert isinstance(result, LLMAdapterResource)

    def test_set_with_explicit_roles(self):
        reg = MockRegistry(
            llms={"mini": EchoLLMAdapter(), "large": EchoLLMAdapterB()},
            embs={"emb": EchoEmbAdapter()},
        )
        rm = ResourceManager(registry=reg, auto_discover=False)
        rm.assign_role(ResourceRole.DEFAULT, "mini") \
          .assign_role(ResourceRole.STRONG, "large") \
          .assign_role(ResourceRole.EMBED, "emb")
        set_resource_manager(rm)
        from cadenza.resource.resource_manager import CADENZA_RESOURCE_MANAGER as RM

        assert isinstance(RM.get(ResourceRole.STRONG), LLMAdapterResource)
        assert isinstance(RM.get(ResourceRole.EMBED), EmbeddingAdapterResource)
        # fast falls back to default
        assert RM.get(ResourceRole.FAST) is RM.get(ResourceRole.DEFAULT)
