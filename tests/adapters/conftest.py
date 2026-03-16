"""
Shared dummy adapter fixtures.

DummyLLMAdapter:
  - Echoes the last message content: "echo:{content}"
  - calls: number of invocations, batches: batch size per call

DummyEmbeddingAdapter:
  - Returns a deterministic embedding based on the sum of character values
  - calls: number of invocations, batches: batch size per call

FlakyLLMAdapter / FlakyEmbeddingAdapter:
  - Raises the given error for the first fail_times calls, then succeeds
"""
from __future__ import annotations

import pytest

from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage


class DummyLLMAdapter:
    def __init__(self, max_batch_size: int = 8) -> None:
        self.model = "dummy-llm"
        self.max_batch_size = max_batch_size
        self.calls: int = 0
        self.batches: list[int] = []

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        self.calls += 1
        self.batches.append(len(batch))
        outputs = []
        for messages in batch:
            raw = messages[-1].content if messages else ""
            # if str, use as-is; if list[ContentPart], serialize via repr (for testing)
            content = raw if isinstance(raw, str) else repr(raw)
            outputs.append(f"echo:{content}")
        usage = Usage(
            prompt_tokens=10 * len(batch),
            completion_tokens=5 * len(batch),
            total_tokens=15 * len(batch),
            cost=0.01 * len(batch),
            requests=len(batch),
        )
        return GenerateResult(outputs=outputs, usage=usage, model=self.model)


class DummyEmbeddingAdapter:
    def __init__(self, max_batch_size: int = 8) -> None:
        self.model = "dummy-emb"
        self.max_batch_size = max_batch_size
        self.calls: int = 0
        self.batches: list[int] = []

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        self.calls += 1
        self.batches.append(len(texts))
        # deterministic: returns a 1-dimensional vector of ASCII sum mod 1000 per character
        embeddings = [[float(sum(ord(c) for c in t) % 1000)] for t in texts]
        usage = Usage(
            prompt_tokens=len(texts),
            total_tokens=len(texts),
            cost=0.001 * len(texts),
            requests=1,
        )
        return EmbedResult(embeddings=embeddings, usage=usage, model=self.model)


class FlakyLLMAdapter:
    def __init__(self, fail_times: int, error: BaseException) -> None:
        self.model = "flaky-llm"
        self.max_batch_size = 8
        self.fail_times = fail_times
        self.error = error
        self.calls: int = 0

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        usage = Usage(prompt_tokens=1, completion_tokens=1, total_tokens=2, cost=0.0, requests=len(batch))
        return GenerateResult(outputs=["ok"] * len(batch), usage=usage, model=self.model)


class FlakyEmbeddingAdapter:
    def __init__(self, fail_times: int, error: BaseException) -> None:
        self.model = "flaky-emb"
        self.max_batch_size = 8
        self.fail_times = fail_times
        self.error = error
        self.calls: int = 0

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        usage = Usage(prompt_tokens=1, total_tokens=1, cost=0.0, requests=1)
        return EmbedResult(embeddings=[[1.0] for _ in texts], usage=usage, model=self.model)


@pytest.fixture
def dummy_llm() -> DummyLLMAdapter:
    return DummyLLMAdapter()


@pytest.fixture
def dummy_emb() -> DummyEmbeddingAdapter:
    return DummyEmbeddingAdapter()
