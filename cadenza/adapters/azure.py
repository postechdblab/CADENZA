from __future__ import annotations

from typing import TYPE_CHECKING, Union

from cadenza.adapters.content_types import AudioContent, ContentPart, ImageContent, TextContent
from cadenza.adapters.types import EmbedResult, GenerateResult, Message, Usage

try:
    from openai import AzureOpenAI
except Exception as exc:
    AzureOpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_IMPORT_ERROR: Exception | None = exc
else:
    _OPENAI_IMPORT_ERROR = None

OPENAI_AVAILABLE = AzureOpenAI is not None

# ── Pricing (USD per 1M tokens) ──────────────────────────────────────────────
# Source: Azure OpenAI pricing page.  Keys are matched by substring so that
# deployment names like "gpt-4.1-mini" or "gpt-4o" resolve correctly.
# Order matters: first match wins, so more specific prefixes come first.

_PRICING_PER_1M: list[tuple[str, float, float]] = [
    # (model_substring, prompt_$/1M, completion_$/1M)
    ("gpt-4.1-mini",  0.40,   1.60),
    ("gpt-4.1-nano",  0.10,   0.40),
    ("gpt-4.1",       2.00,   8.00),
    ("gpt-4o-mini",   0.15,   0.60),
    ("gpt-4o",        2.50,  10.00),
    ("gpt-4-turbo",  10.00,  30.00),
    ("gpt-4",        30.00,  60.00),
    ("gpt-3.5",       0.50,   1.50),
    ("text-embedding-3-large", 0.13, 0.0),
    ("text-embedding-3-small", 0.02, 0.0),
    ("text-embedding-ada",     0.10, 0.0),
]


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from token counts and model name."""
    model_lower = model.lower()
    for substring, prompt_rate, completion_rate in _PRICING_PER_1M:
        if substring in model_lower:
            return (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000
    return 0.0


def get_azure_ad_token_provider():
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except Exception as exc:
        raise RuntimeError("azure-identity is not available.") from exc
    credential = DefaultAzureCredential()
    return get_bearer_token_provider(credential, "https://cognitiveservices.azure.com/.default")


def azure_common_config(
    *,
    endpoint_env: str = "AZURE_OPENAI_ENDPOINT",
    api_version_env: str = "AZURE_OPENAI_API_VERSION",
    default_endpoint: str = "https://llm-db.cognitiveservices.azure.com/",
    default_api_version: str = "2024-12-01-preview",
) -> dict:
    import os
    from httpx import Timeout
    endpoint = os.getenv(endpoint_env, default_endpoint)
    api_version = os.getenv(api_version_env, default_api_version)
    token_provider = get_azure_ad_token_provider()
    return {
        "api_version": api_version,
        "azure_endpoint": endpoint,
        "azure_ad_token_provider": token_provider,
        # Default connect=5s is too short when many parallel requests compete
        # for TCP connections. 30s connect + 600s read handles large batches.
        "timeout": Timeout(connect=30.0, read=600.0, write=600.0, pool=600.0),
    }


def _format_part(part: ContentPart) -> dict:
    """Converts a single ContentPart to a dict in OpenAI API format."""
    if isinstance(part, TextContent):
        return {"type": "text", "text": part.text}
    elif isinstance(part, ImageContent):
        return {
            "type": "image_url",
            "image_url": {"url": part.url, "detail": part.detail},
        }
    elif isinstance(part, AudioContent):
        return {
            "type": "input_audio",
            "input_audio": {"data": part.data, "format": part.format},
        }
    else:
        raise TypeError(f"Unknown ContentPart type: {type(part)!r}")


def _format_content(content: Union[str, list]) -> Union[str, list]:
    """Converts Message.content to the format expected by the OpenAI API.

    - str → str (passed through as-is)
    - list[ContentPart] → list[dict] (each part converted to OpenAI format)
    """
    if isinstance(content, str):
        return content
    return [_format_part(p) for p in content]


def _format_message(message: Message) -> dict:
    """Converts a Message to an OpenAI API message dict."""
    return {"role": message.role, "content": _format_content(message.content)}


class AzureOpenAIChatAdapter:
    """
    Azure OpenAI chat completion adapter.
    The client is created externally and injected (not recreated on every call).
    Supports text, image, and audio multimodal content.
    """

    def __init__(self, model: str, client: "AzureOpenAI", max_batch_size: int = 20) -> None:
        if AzureOpenAI is None:
            raise RuntimeError("openai package is required for AzureOpenAIChatAdapter.") from _OPENAI_IMPORT_ERROR
        self.model = model
        self.max_batch_size = max_batch_size
        self._client = client

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        deployment = self.model.split("/")[-1]
        usage = Usage()

        if len(batch) <= 1:
            # Single request — no threading overhead
            import time as _time
            outputs: list[str] = []
            latencies: list[float] = []
            for messages in batch:
                api_messages = [_format_message(m) for m in messages]
                t0 = _time.perf_counter()
                resp = self._client.chat.completions.create(
                    model=deployment,
                    messages=api_messages,
                    **kwargs,
                )
                latencies.append(_time.perf_counter() - t0)
                outputs.append(resp.choices[0].message.content or "")
                if resp.usage:
                    usage.prompt_tokens += int(resp.usage.prompt_tokens or 0)
                    usage.completion_tokens += int(resp.usage.completion_tokens or 0)
                    usage.total_tokens += int(resp.usage.total_tokens or 0)
        else:
            # Parallel requests via thread pool
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _call(idx_messages):
                import time as _time
                idx, messages = idx_messages
                api_messages = [_format_message(m) for m in messages]
                t0 = _time.perf_counter()
                resp = self._client.chat.completions.create(
                    model=deployment,
                    messages=api_messages,
                    **kwargs,
                )
                latency = _time.perf_counter() - t0
                return idx, resp, latency

            results = [None] * len(batch)
            latencies = [0.0] * len(batch)
            with ThreadPoolExecutor(max_workers=min(len(batch), self.max_batch_size)) as pool:
                futures = [pool.submit(_call, (i, msgs)) for i, msgs in enumerate(batch)]
                for future in as_completed(futures):
                    idx, resp, lat = future.result()
                    results[idx] = resp
                    latencies[idx] = lat

            # Accumulate tokens from thread results in the main thread (thread-safe).
            outputs = []
            for resp in results:
                outputs.append(resp.choices[0].message.content or "")
                if resp.usage:
                    usage.prompt_tokens += int(resp.usage.prompt_tokens or 0)
                    usage.completion_tokens += int(resp.usage.completion_tokens or 0)
                    usage.total_tokens += int(resp.usage.total_tokens or 0)

        usage.requests = len(batch)
        usage.cost = _estimate_cost(self.model, usage.prompt_tokens, usage.completion_tokens)
        # Estimated production latency = max per-request latency (parallel batch).
        if latencies:
            usage.estimated_latency_sec = max(latencies)
        return GenerateResult(
            outputs=outputs, usage=usage, model=self.model,
            per_request_latencies=latencies,
        )


class AzureOpenAIEmbeddingAdapter:
    """
    Azure OpenAI embedding adapter.
    The client is created externally and injected.
    """

    def __init__(self, model: str, client: "AzureOpenAI", max_batch_size: int = 64) -> None:
        if AzureOpenAI is None:
            raise RuntimeError("openai package is required for AzureOpenAIEmbeddingAdapter.") from _OPENAI_IMPORT_ERROR
        self.model = model
        self.max_batch_size = max_batch_size
        self._client = client

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        deployment = self.model.split("/")[-1]
        resp = self._client.embeddings.create(model=deployment, input=texts, **kwargs)
        embeddings = [item.embedding for item in resp.data]
        usage = Usage()
        if resp.usage:
            usage.prompt_tokens = int(resp.usage.prompt_tokens or 0)
            usage.total_tokens = int(resp.usage.total_tokens or 0)
        usage.requests = 1
        usage.cost = _estimate_cost(self.model, usage.prompt_tokens, 0)
        return EmbedResult(embeddings=embeddings, usage=usage, model=self.model)
