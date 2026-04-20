from cadenza.adapters.content_types import (
    AudioContent,
    ContentPart,
    ImageContent,
    TextContent,
    serialize_content,
    serialize_part,
)
from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage
from cadenza.adapters.protocol import LLMAdapter, EmbeddingAdapter
from cadenza.adapters.registry import ClientRegistry
from cadenza.adapters.batching import BatchingLLMAdapter, BatchingEmbeddingAdapter
from cadenza.adapters.caching import (
    CachingLLMAdapter,
    CachingEmbeddingAdapter,
    InMemoryLLMCache,
    InMemoryEmbeddingCache,
)
from cadenza.adapters.retry import RetryingLLMAdapter, RetryingEmbeddingAdapter, RetryPolicy
from cadenza.adapters.azure import (
    AzureOpenAIChatAdapter,
    AzureOpenAIEmbeddingAdapter,
    _format_content,
    _format_message,
    _format_part,
)
from cadenza.adapters.openai import OpenAIChatAdapter, openai_common_config

__all__ = [
    # content types
    "TextContent",
    "ImageContent",
    "AudioContent",
    "ContentPart",
    "serialize_content",
    "serialize_part",
    # core types
    "Message",
    "Usage",
    "GenerateResult",
    "EmbedResult",
    # protocols
    "LLMAdapter",
    "EmbeddingAdapter",
    # registry
    "ClientRegistry",
    # wrappers
    "BatchingLLMAdapter",
    "BatchingEmbeddingAdapter",
    "CachingLLMAdapter",
    "CachingEmbeddingAdapter",
    "InMemoryLLMCache",
    "InMemoryEmbeddingCache",
    "RetryingLLMAdapter",
    "RetryingEmbeddingAdapter",
    "RetryPolicy",
    # azure adapters
    "AzureOpenAIChatAdapter",
    "AzureOpenAIEmbeddingAdapter",
    # openai (public) adapters
    "OpenAIChatAdapter",
    "openai_common_config",
]
