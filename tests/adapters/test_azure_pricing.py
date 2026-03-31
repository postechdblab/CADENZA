"""
Tests for token-to-USD cost estimation.
"""
from __future__ import annotations

import pytest

from cadenza.adapters.pricing import estimate_cost as _estimate_cost


class TestEstimateCost:

    def test_gpt4_1_mini_cost(self):
        # 1000 prompt + 500 completion tokens
        cost = _estimate_cost("gpt-4.1-mini", 1000, 500)
        # 1000 * 0.40/1M + 500 * 1.60/1M = 0.0004 + 0.0008 = 0.0012
        assert cost == pytest.approx(0.0012)

    def test_gpt4_1_cost(self):
        cost = _estimate_cost("gpt-4.1", 1000, 500)
        # 1000 * 2.0/1M + 500 * 8.0/1M = 0.002 + 0.004 = 0.006
        assert cost == pytest.approx(0.006)

    def test_gpt4_1_mini_matches_before_gpt4_1(self):
        """gpt-4.1-mini should not match gpt-4.1 pricing."""
        mini_cost = _estimate_cost("gpt-4.1-mini", 1000, 1000)
        full_cost = _estimate_cost("gpt-4.1", 1000, 1000)
        assert mini_cost < full_cost

    def test_gpt4o_mini_cost(self):
        cost = _estimate_cost("gpt-4o-mini", 10000, 5000)
        # 10000 * 0.15/1M + 5000 * 0.60/1M = 0.0015 + 0.003 = 0.0045
        assert cost == pytest.approx(0.0045)

    def test_embedding_cost_no_completion(self):
        cost = _estimate_cost("text-embedding-3-small", 5000, 0)
        # 5000 * 0.02/1M = 0.0001
        assert cost == pytest.approx(0.0001)

    def test_unknown_model_returns_zero(self):
        cost = _estimate_cost("unknown-model-xyz", 10000, 5000)
        assert cost == 0.0

    def test_zero_tokens_zero_cost(self):
        cost = _estimate_cost("gpt-4.1", 0, 0)
        assert cost == 0.0

    def test_case_insensitive(self):
        cost1 = _estimate_cost("GPT-4.1-mini", 1000, 500)
        cost2 = _estimate_cost("gpt-4.1-mini", 1000, 500)
        assert cost1 == cost2

    def test_deployment_suffix(self):
        """Model names like 'mydeployment/gpt-4.1-mini' should also work."""
        cost = _estimate_cost("mydeployment/gpt-4.1-mini", 1000, 500)
        assert cost == pytest.approx(0.0012)

    def test_nano_cheaper_than_mini(self):
        nano_cost = _estimate_cost("gpt-4.1-nano", 1000, 1000)
        mini_cost = _estimate_cost("gpt-4.1-mini", 1000, 1000)
        assert nano_cost < mini_cost
