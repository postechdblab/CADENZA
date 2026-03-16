"""ResourceManager behavior tests."""
from __future__ import annotations

import pandas as pd
import pytest

from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage
from cadenza.resource.base_resource import BaseAPIResource, BaseResource
from cadenza.resource.bridges import EmbeddingAdapterResource, LLMAdapterResource
from cadenza.resource.resource_manager import CostProfile, ResourceManager
from tests.resource.conftest import DummyAPIResource, DummyResource


# ---------------------------------------------------------------------------
# Simple adapters (for bridge tests)
# ---------------------------------------------------------------------------


class EchoLLMAdapter:
    model = "echo-llm"
    max_batch_size = 4

    def generate(self, batch, **kwargs):
        outputs = [msgs[-1].content for msgs in batch]
        u = Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8, cost=0.002, requests=len(batch))
        return GenerateResult(outputs=outputs, usage=u, model=self.model)


class EchoEmbAdapter:
    model = "echo-emb"
    max_batch_size = 4

    def embed(self, texts, **kwargs):
        embeddings = [[1.0] for _ in texts]
        u = Usage(prompt_tokens=len(texts), total_tokens=len(texts), cost=0.001, requests=1)
        return EmbedResult(embeddings=embeddings, usage=u, model=self.model)


# ---------------------------------------------------------------------------
# Simple ClientRegistry mock
# ---------------------------------------------------------------------------


class MockRegistry:
    def __init__(self, llms=None, embs=None):
        self._llms = llms or {}
        self._embs = embs or {}

    def llm_names(self):
        return list(self._llms.keys())

    def embedding_names(self):
        return list(self._embs.keys())

    def get_llm(self, name):
        return self._llms[name]

    def get_embedding(self, name):
        return self._embs[name]


# ---------------------------------------------------------------------------
# Basic register / get
# ---------------------------------------------------------------------------


class TestRegisterAndGet:
    def test_register_and_get_by_name(self):
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res, tool_name="test-tool")
        retrieved = rm.get("test-tool")
        assert retrieved is res

    def test_get_nonexistent_raises_key_error(self):
        rm = ResourceManager(auto_discover=False)
        with pytest.raises(KeyError):
            rm.get("nonexistent")

    def test_list_names_after_register(self):
        rm = ResourceManager(auto_discover=False)
        rm.register(DummyResource(), tool_name="tool-a")
        rm.register(DummyResource(), tool_name="tool-b")
        names = rm.list_names()
        assert "tool-a" in names
        assert "tool-b" in names

    def test_register_uses_resource_name_if_no_tool_name(self):
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res)
        assert "dummy-resource" in rm.list_names()

    def test_overwrite_existing_resource(self):
        rm = ResourceManager(auto_discover=False)
        res1 = DummyResource(suffix="_a")
        res2 = DummyResource(suffix="_b")
        rm.register(res1, tool_name="tool")
        rm.register(res2, tool_name="tool")
        # Second registration should overwrite the first
        assert rm.get("tool") is res2


# ---------------------------------------------------------------------------
# auto_discover=False → empty registry
# ---------------------------------------------------------------------------


class TestAutoDiscoverFalse:
    def test_empty_when_auto_discover_false(self):
        rm = ResourceManager(auto_discover=False)
        assert rm.list_names() == []


# ---------------------------------------------------------------------------
# _bridge_from_registry
# ---------------------------------------------------------------------------


class TestBridgeFromRegistry:
    def test_llm_adapter_bridged(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        assert "echo-llm" in rm.list_names()
        tool = rm.get("echo-llm")
        assert isinstance(tool, LLMAdapterResource)

    def test_embedding_adapter_bridged(self):
        registry = MockRegistry(embs={"echo-emb": EchoEmbAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        assert "echo-emb" in rm.list_names()
        tool = rm.get("echo-emb")
        assert isinstance(tool, EmbeddingAdapterResource)

    def test_both_adapters_bridged(self):
        registry = MockRegistry(
            llms={"echo-llm": EchoLLMAdapter()},
            embs={"echo-emb": EchoEmbAdapter()},
        )
        rm = ResourceManager(registry=registry, auto_discover=False)
        assert "echo-llm" in rm.list_names()
        assert "echo-emb" in rm.list_names()

    def test_bridged_llm_predict_batch_works(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-llm")
        df = pd.DataFrame({"text": ["hello"]})
        result = tool.predict_batch(df)
        assert result["response"].iloc[0] == "hello"

    def test_bridged_emb_predict_batch_works(self):
        registry = MockRegistry(embs={"echo-emb": EchoEmbAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-emb")
        df = pd.DataFrame({"text": ["hello"]})
        result = tool.predict_batch(df)
        assert result["embedding"].iloc[0] == [1.0]

    def test_no_registry_no_bridge(self):
        rm = ResourceManager(registry=None, auto_discover=False)
        assert rm.list_names() == []


# ---------------------------------------------------------------------------
# device = -1 when no GPU is available
# ---------------------------------------------------------------------------


class TestDeviceAssignment:
    def test_device_is_valid_integer(self):
        """device must be an integer: >= 0 if GPU is available, -1 otherwise."""
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res, tool_name="d")
        assert isinstance(res.device, int)
        assert res.device >= -1

    def test_api_resource_device_is_assigned(self):
        """API resources also have a device value assigned."""
        rm = ResourceManager(auto_discover=False)
        api_res = DummyAPIResource()
        rm.register(api_res, tool_name="api")
        assert isinstance(api_res.device, int)


# ---------------------------------------------------------------------------
# Instance isolation
# ---------------------------------------------------------------------------


class TestInstanceIsolation:
    def test_two_managers_are_independent(self):
        rm1 = ResourceManager(auto_discover=False)
        rm2 = ResourceManager(auto_discover=False)
        rm1.register(DummyResource(), tool_name="only-in-rm1")
        assert "only-in-rm1" not in rm2.list_names()


# ---------------------------------------------------------------------------
# unload
# ---------------------------------------------------------------------------


class TestUnload:
    def test_unload_local_resource(self):
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res, tool_name="t")
        res.initialize()
        rm.unload("t")
        assert not res._is_initialized

    def test_unload_api_resource_is_noop(self):
        rm = ResourceManager(auto_discover=False)
        api_res = DummyAPIResource()
        rm.register(api_res, tool_name="api")
        rm.unload("api")
        assert api_res._is_initialized  # API resource: no-op


# ---------------------------------------------------------------------------
# batch_size
# ---------------------------------------------------------------------------


class TestBatchSize:
    def test_default_batch_size(self):
        rm = ResourceManager(auto_discover=False)
        assert rm.get_batch_size() == 32

    def test_custom_batch_size_in_constructor(self):
        rm = ResourceManager(auto_discover=False, batch_size=16)
        assert rm.get_batch_size() == 16

    def test_set_batch_size(self):
        rm = ResourceManager(auto_discover=False)
        rm.set_batch_size(8)
        assert rm.get_batch_size() == 8

    def test_resource_uses_rm_batch_size(self):
        rm = ResourceManager(auto_discover=False, batch_size=2)
        res = DummyResource()
        rm.register(res, tool_name="r")

        chunk_sizes = []
        original = res._predict_batch_impl

        def tracking(inputs):
            chunk_sizes.append(len(inputs))
            return original(inputs)

        res._predict_batch_impl = tracking  # type: ignore[method-assign]
        res.initialize()

        df = pd.DataFrame({"text": ["a", "b", "c", "d", "e"]})
        rm.get("r").predict_batch(df)

        # 5 items with batch size 2 → [2, 2, 1]
        assert chunk_sizes == [2, 2, 1]


# ---------------------------------------------------------------------------
# get_all_resource_descriptions
# ---------------------------------------------------------------------------


class TestGetAllResourceDescriptions:
    def setup_method(self):
        self.rm = ResourceManager(auto_discover=False)
        self.rm.register(DummyResource(), tool_name="local-tool")
        self.rm.register(DummyAPIResource(), tool_name="api-tool")

    def test_all_scope_includes_both(self):
        desc = self.rm.get_all_resource_descriptions(scope="all")
        assert "local-tool" in desc
        assert "api-tool" in desc

    def test_api_only_scope(self):
        desc = self.rm.get_all_resource_descriptions(scope="api_only")
        assert "api-tool" in desc
        assert "local-tool" not in desc

    def test_exclude_api_scope(self):
        desc = self.rm.get_all_resource_descriptions(scope="exclude_api")
        assert "local-tool" in desc
        assert "api-tool" not in desc

    def test_empty_manager_returns_no_resources_message(self):
        rm = ResourceManager(auto_discover=False)
        desc = rm.get_all_resource_descriptions()
        assert "No resources registered" in desc

    def test_scope_mismatch_returns_no_matching_message(self):
        rm = ResourceManager(auto_discover=False)
        rm.register(DummyResource(), tool_name="local-only")
        desc = rm.get_all_resource_descriptions(scope="api_only")
        assert "No matching resources" in desc


# ---------------------------------------------------------------------------
# get_global_usage_snapshot
# ---------------------------------------------------------------------------


class TestGetGlobalUsageSnapshot:
    def test_snapshot_includes_all_resources(self):
        rm = ResourceManager(auto_discover=False)
        rm.register(DummyResource(), tool_name="local")
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm._bridge_from_registry(registry)
        snap = rm.get_global_usage_snapshot()
        assert "local" in snap
        assert "echo-llm" in snap

    def test_local_resource_snapshot_type(self):
        rm = ResourceManager(auto_discover=False)
        rm.register(DummyResource(), tool_name="local")
        snap = rm.get_global_usage_snapshot()
        assert snap["local"]["type"] == "local"
        assert "runtime_seconds" in snap["local"]

    def test_api_resource_snapshot_type(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        snap = rm.get_global_usage_snapshot()
        assert snap["echo-llm"]["type"] == "api"
        assert "cost_usd" in snap["echo-llm"]
        assert "prompt_tokens" in snap["echo-llm"]
        assert "completion_tokens" in snap["echo-llm"]
        assert "runtime_seconds" in snap["echo-llm"]

    def test_snapshot_reflects_usage_after_call(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-llm")
        tool.predict_batch(pd.DataFrame({"text": ["hello"]}))
        snap = rm.get_global_usage_snapshot()
        assert snap["echo-llm"]["cost_usd"] == pytest.approx(0.002)
        assert snap["echo-llm"]["prompt_tokens"] == 5
        assert snap["echo-llm"]["completion_tokens"] == 3


# ---------------------------------------------------------------------------
# CostTracker / CostProfile
# ---------------------------------------------------------------------------


class TestCostTracker:
    def test_context_manager_returns_tracker(self):
        rm = ResourceManager(auto_discover=False)
        with rm.track_cost() as tracker:
            assert tracker is not None

    def test_profile_returns_cost_profile(self):
        rm = ResourceManager(auto_discover=False)
        with rm.track_cost() as tracker:
            pass
        profile = tracker.profile()
        assert isinstance(profile, CostProfile)

    def test_api_cost_accumulates_in_profile(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-llm")
        with rm.track_cost() as tracker:
            tool.predict_batch(pd.DataFrame({"text": ["hello"]}))
        profile = tracker.profile()
        # EchoLLMAdapter.generate → cost=0.002
        assert profile.api_cost_usd == pytest.approx(0.002)
        assert profile.local_compute_cost_usd == 0.0
        assert profile.total_cost_usd == pytest.approx(0.002)

    def test_api_tokens_in_profile_details(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-llm")
        with rm.track_cost() as tracker:
            tool.predict_batch(pd.DataFrame({"text": ["hello"]}))
        profile = tracker.profile()
        detail = profile.details["echo-llm"]
        assert detail["type"] == "api"
        assert detail["prompt_tokens"] == 5
        assert detail["completion_tokens"] == 3

    def test_local_compute_cost_excluded_by_default(self):
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res, tool_name="local")
        with rm.track_cost() as tracker:
            rm.get("local").predict_batch(pd.DataFrame({"text": ["a"]}))
        profile = tracker.profile()
        # local is not in details because include_local=False
        assert "local" not in profile.details
        assert profile.local_compute_cost_usd == 0.0

    def test_local_compute_cost_included_when_flag_set(self):
        rm = ResourceManager(auto_discover=False)
        res = DummyResource()
        rm.register(res, tool_name="local")
        with rm.track_cost(include_local=True, gpu_hourly_rate=3600.0) as tracker:
            # gpu_hourly_rate=3600 → 1 second of execution = $1.0 (for easy calculation)
            rm.get("local").predict_batch(pd.DataFrame({"text": ["a"]}))
        profile = tracker.profile()
        assert "local" in profile.details
        assert profile.local_compute_cost_usd > 0.0
        assert profile.details["local"]["type"] == "local"
        assert "compute_cost_usd" in profile.details["local"]

    def test_wall_clock_is_positive(self):
        rm = ResourceManager(auto_discover=False)
        with rm.track_cost() as tracker:
            pass
        profile = tracker.profile()
        assert profile.wall_clock_seconds >= 0.0

    def test_only_delta_cost_counted(self):
        """Accumulated cost before entering the with block is subtracted."""
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        tool = rm.get("echo-llm")
        # Call once before the with block
        tool.predict_batch(pd.DataFrame({"text": ["pre"]}))
        # Call once more inside the with block
        with rm.track_cost() as tracker:
            tool.predict_batch(pd.DataFrame({"text": ["inside"]}))
        profile = tracker.profile()
        # Only the 1 call inside the with block is reflected → cost=0.002
        assert profile.api_cost_usd == pytest.approx(0.002)

    def test_combined_api_and_local_costs(self):
        registry = MockRegistry(llms={"echo-llm": EchoLLMAdapter()})
        rm = ResourceManager(registry=registry, auto_discover=False)
        local_res = DummyResource()
        rm.register(local_res, tool_name="local")
        with rm.track_cost(include_local=True, gpu_hourly_rate=3600.0) as tracker:
            rm.get("echo-llm").predict_batch(pd.DataFrame({"text": ["hello"]}))
            rm.get("local").predict_batch(pd.DataFrame({"text": ["world"]}))
        profile = tracker.profile()
        assert profile.api_cost_usd > 0.0
        assert profile.local_compute_cost_usd > 0.0
        assert profile.total_cost_usd == pytest.approx(
            profile.api_cost_usd + profile.local_compute_cost_usd
        )
