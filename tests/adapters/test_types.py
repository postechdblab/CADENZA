"""Tests for Usage, Message, GenerateResult, EmbedResult data types."""
from __future__ import annotations

import pytest

from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage


class TestUsageArithmetic:
    def test_add(self):
        a = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.01, requests=1)
        b = Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30, cost=0.02, requests=2)
        c = a + b
        assert c.prompt_tokens == 30
        assert c.completion_tokens == 15
        assert c.total_tokens == 45
        assert c.cost == pytest.approx(0.03)
        assert c.requests == 3

    def test_iadd(self):
        a = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15, cost=0.01, requests=1)
        b = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7, cost=0.005, requests=1)
        a += b
        assert a.prompt_tokens == 15
        assert a.completion_tokens == 7
        assert a.total_tokens == 22
        assert a.cost == pytest.approx(0.015)
        assert a.requests == 2

    def test_sub(self):
        a = Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30, cost=0.02, requests=2)
        b = Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7, cost=0.005, requests=1)
        c = a - b
        assert c.prompt_tokens == 15
        assert c.completion_tokens == 8
        assert c.total_tokens == 23
        assert c.cost == pytest.approx(0.015)
        assert c.requests == 1

    def test_iadd_does_not_mutate_rhs(self):
        a = Usage(prompt_tokens=10)
        b = Usage(prompt_tokens=5)
        a += b
        assert b.prompt_tokens == 5  # b is unchanged

    def test_add_returns_new_instance(self):
        a = Usage(prompt_tokens=10)
        b = Usage(prompt_tokens=5)
        c = a + b
        assert c is not a
        assert c is not b


class TestUsageNormalized:
    def test_fills_total_when_zero(self):
        u = Usage(prompt_tokens=10, completion_tokens=5)
        assert u.total_tokens == 0
        u.normalized()
        assert u.total_tokens == 15

    def test_noop_when_total_already_set(self):
        u = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=999)
        u.normalized()
        assert u.total_tokens == 999

    def test_returns_self(self):
        u = Usage(prompt_tokens=3, completion_tokens=2)
        result = u.normalized()
        assert result is u


class TestUsageValidation:
    def test_negative_prompt_tokens_raises(self):
        with pytest.raises(ValueError, match="prompt_tokens"):
            Usage(prompt_tokens=-1)

    def test_negative_completion_tokens_raises(self):
        with pytest.raises(ValueError, match="completion_tokens"):
            Usage(completion_tokens=-1)

    def test_negative_total_tokens_raises(self):
        with pytest.raises(ValueError, match="total_tokens"):
            Usage(total_tokens=-1)

    def test_negative_cost_raises(self):
        with pytest.raises(ValueError, match="cost"):
            Usage(cost=-0.01)

    def test_zero_values_are_valid(self):
        u = Usage()
        assert u.prompt_tokens == 0
        assert u.cost == 0.0


class TestMessage:
    def test_fields(self):
        m = Message(role="user", content="hello")
        assert m.role == "user"
        assert m.content == "hello"

    def test_system_role(self):
        m = Message(role="system", content="You are helpful.")
        assert m.role == "system"

    def test_assistant_role(self):
        m = Message(role="assistant", content="Sure!")
        assert m.role == "assistant"


class TestGenerateResult:
    def test_fields(self):
        u = Usage()
        r = GenerateResult(outputs=["out1", "out2"], usage=u, model="test-model")
        assert r.outputs == ["out1", "out2"]
        assert r.model == "test-model"
        assert r.usage is u

    def test_empty_outputs(self):
        r = GenerateResult(outputs=[], usage=Usage(), model="m")
        assert r.outputs == []


class TestEmbedResult:
    def test_fields(self):
        u = Usage()
        r = EmbedResult(embeddings=[[1.0, 2.0], [3.0, 4.0]], usage=u, model="emb-model")
        assert r.embeddings == [[1.0, 2.0], [3.0, 4.0]]
        assert r.model == "emb-model"
        assert r.usage is u

    def test_empty_embeddings(self):
        r = EmbedResult(embeddings=[], usage=Usage(), model="m")
        assert r.embeddings == []
