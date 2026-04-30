"""
adapters/openai.py
──────────────────────────────
Thin OpenAI chat-completions adapter that targets the public OpenAI
platform (``api.openai.com``) rather than Azure. Mirrors
:class:`AzureOpenAIChatAdapter` so the ResourceManager can slot it in
exactly the same way. Created specifically because Azure's ``gpt-4.1``
family does not accept ``input_audio`` content blocks — this adapter
exists to route *audio* sem_filter / sem_map calls to OpenAI's
``gpt-4o-mini-audio-preview`` (or ``gpt-audio-mini``) which does.

The public-OpenAI client authenticates with ``OPENAI_API_KEY``
(env var). The adapter shares :func:`_format_message` from
``cadenza.adapters.azure`` so content-part encoding (text / image /
input_audio) stays identical across Azure and OpenAI call paths.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from cadenza.adapters.azure import _format_message
from cadenza.adapters.pricing import estimate_cost as _estimate_cost
from cadenza.adapters.types import GenerateResult, Message, Usage

try:
    from openai import OpenAI
except Exception as exc:  # pragma: no cover - import guard
    OpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_IMPORT_ERROR: Exception | None = exc
else:
    _OPENAI_IMPORT_ERROR = None


def openai_common_config(
    *,
    api_key_env: str = "OPENAI_API_KEY",
    timeout_sec: float = 600.0,
) -> dict:
    """Return kwargs for ``openai.OpenAI(**kwargs)``.

    Reads the key from env so the secret doesn't live in source files.
    """
    import os
    from httpx import Timeout

    api_key = os.getenv(api_key_env)
    if not api_key:
        raise RuntimeError(
            f"OpenAI adapter requires env var {api_key_env!r} to be set."
        )
    return {
        "api_key": api_key,
        "timeout": Timeout(
            connect=30.0, read=timeout_sec, write=timeout_sec, pool=timeout_sec,
        ),
        # OpenAI's audio-preview models are throttled at a much lower RPM
        # (~400) than the generic chat models. A single ``generate`` call
        # with ~1k audio rows trips the 429 limit and the SDK's default
        # ``max_retries=2`` exhausts before the bucket refills. Bumping
        # this gives the SDK enough headroom to back off and succeed,
        # which is essential for cars Q6/Q7 (871 audio rows in one batch)
        # without falling back to the LOTUS path.
        "max_retries": 10,
    }


class OpenAIChatAdapter:
    """Direct OpenAI chat-completions adapter.

    Accepts the full Cadenza ``Message`` protocol (text + images + audio).
    On audio-capable models (``gpt-4o-audio-preview``,
    ``gpt-4o-mini-audio-preview``, ``gpt-audio``, ``gpt-audio-mini``)
    the ``input_audio`` content blocks are accepted natively.
    """

    def __init__(
        self,
        model: str,
        client: "OpenAI",
        max_batch_size: int = 20,
    ) -> None:
        if OpenAI is None:
            raise RuntimeError(
                "openai package is required for OpenAIChatAdapter."
            ) from _OPENAI_IMPORT_ERROR
        self.model = model
        self.max_batch_size = max_batch_size
        self._client = client
        # Cumulative usage across all generate() calls. Per-call usage is
        # already returned in GenerateResult, but runners aggregate cost
        # from a single adapter-level counter (mirrors lotus.settings.lm
        # .stats.physical_usage that the LotusLMAdapter exposes). Without
        # this, audio direct_exec calls leave ``metric.token_usage = 0``
        # and ``money_cost = 0`` even when real OpenAI calls were made.
        self._cumulative_usage = Usage()

    def generate(
        self, batch: list[list[Message]], **kwargs
    ) -> GenerateResult:
        # OpenAI passes the bare model id (no deployment aliasing).
        deployment = self.model.split("/")[-1]
        usage = Usage()

        if len(batch) <= 1:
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
                    usage.completion_tokens += int(
                        resp.usage.completion_tokens or 0
                    )
                    usage.total_tokens += int(resp.usage.total_tokens or 0)
        else:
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
            with ThreadPoolExecutor(
                max_workers=min(len(batch), self.max_batch_size)
            ) as pool:
                futures = [
                    pool.submit(_call, (i, msgs))
                    for i, msgs in enumerate(batch)
                ]
                for future in as_completed(futures):
                    idx, resp, lat = future.result()
                    results[idx] = resp
                    latencies[idx] = lat

            outputs = []
            for resp in results:
                outputs.append(resp.choices[0].message.content or "")
                if resp.usage:
                    usage.prompt_tokens += int(resp.usage.prompt_tokens or 0)
                    usage.completion_tokens += int(
                        resp.usage.completion_tokens or 0
                    )
                    usage.total_tokens += int(resp.usage.total_tokens or 0)

        usage.requests = len(batch)
        usage.cost = _estimate_cost(
            self.model, usage.prompt_tokens, usage.completion_tokens
        )
        if latencies:
            usage.estimated_latency_sec = max(latencies)
        # Roll into the adapter-level cumulative counter for runner-side
        # aggregation (see GenericCadenzaRunner._update_token_usage).
        self._cumulative_usage.prompt_tokens     += usage.prompt_tokens
        self._cumulative_usage.completion_tokens += usage.completion_tokens
        self._cumulative_usage.total_tokens      += usage.total_tokens
        self._cumulative_usage.requests          += usage.requests
        self._cumulative_usage.cost              += usage.cost
        return GenerateResult(
            outputs=outputs,
            usage=usage,
            model=self.model,
            per_request_latencies=latencies,
        )

    @property
    def cumulative_usage(self) -> Usage:
        """Adapter-lifetime usage across all ``generate()`` calls."""
        return self._cumulative_usage

    def reset_usage(self) -> None:
        """Zero the cumulative counter — used by per-query bookkeeping."""
        self._cumulative_usage = Usage()
