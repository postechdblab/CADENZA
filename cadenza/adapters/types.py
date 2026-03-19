from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

from cadenza.adapters.content_types import AudioContent, ContentPart, ImageContent, TextContent


@dataclass
class Message:
    """A single message passed to the LLM.

    content:
        str — plain text (backwards compatible).
        list[ContentPart] — mixed multimodal content of text, image, and audio.
    """

    role: str    # "system" | "user" | "assistant"
    content: Union[str, list[ContentPart]]

    def as_parts(self) -> list[ContentPart]:
        """Always returns content as a list of ContentPart.

        If content is a str, it is wrapped in a single TextContent.
        """
        if isinstance(self.content, str):
            return [TextContent(text=self.content)]
        return list(self.content)

    def is_multimodal(self) -> bool:
        """Returns True if the content contains ImageContent or AudioContent."""
        if isinstance(self.content, str):
            return False
        return any(isinstance(p, (ImageContent, AudioContent)) for p in self.content)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0   # if 0, normalized() fills it with prompt+completion
    cost: float = 0.0       # calculated directly by the adapter (USD)
    requests: int = 0
    estimated_latency_sec: float = 0.0  # estimated production latency (for cache-aware BO)

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0:
            raise ValueError(f"prompt_tokens must be >= 0, got {self.prompt_tokens}")
        if self.completion_tokens < 0:
            raise ValueError(f"completion_tokens must be >= 0, got {self.completion_tokens}")
        if self.total_tokens < 0:
            raise ValueError(f"total_tokens must be >= 0, got {self.total_tokens}")
        if self.cost < 0:
            raise ValueError(f"cost must be >= 0.0, got {self.cost}")

    def normalized(self) -> "Usage":
        if self.total_tokens == 0:
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost=self.cost + other.cost,
            requests=self.requests + other.requests,
            estimated_latency_sec=self.estimated_latency_sec + other.estimated_latency_sec,
        )

    def __iadd__(self, other: "Usage") -> "Usage":
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cost += other.cost
        self.requests += other.requests
        self.estimated_latency_sec += other.estimated_latency_sec
        return self

    def __sub__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens - other.prompt_tokens,
            completion_tokens=self.completion_tokens - other.completion_tokens,
            total_tokens=self.total_tokens - other.total_tokens,
            cost=self.cost - other.cost,
            requests=self.requests - other.requests,
            estimated_latency_sec=self.estimated_latency_sec - other.estimated_latency_sec,
        )


@dataclass
class GenerateResult:
    outputs: list[str]
    usage: Usage
    model: str
    per_request_latencies: list[float] = field(default_factory=list)
    # Per-request wall time in seconds. Empty = not measured.


@dataclass
class EmbedResult:
    embeddings: list[list[float]]
    usage: Usage
    model: str
