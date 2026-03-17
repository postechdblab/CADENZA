from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, Type

from cadenza.adapters.protocol import EmbeddingAdapter, LLMAdapter
from cadenza.adapters.types import EmbedResult, GenerateResult, Message

logger = logging.getLogger(__name__)


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: float = 0.1
    retryable_statuses: Tuple[int, ...] = (408, 429, 500, 502, 503, 504)
    non_retryable_statuses: Tuple[int, ...] = (400, 401, 403, 404)
    non_retryable_substrings: Tuple[str, ...] = (
        "content filter",
        "content_filter",
        "policy",
        "safety",
        "invalid request",
        "invalid_request",
        "quota",
        "insufficient_quota",
        "not allowed",
    )
    retry_on_exceptions: Tuple[Type[BaseException], ...] = (TimeoutError, ConnectionError)
    should_retry: Optional[Callable[[BaseException, int], bool]] = field(default=None, compare=False)


def _extract_status(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "http_status", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _is_non_retryable(exc: BaseException, policy: RetryPolicy) -> bool:
    msg = str(exc).lower()
    if any(s in msg for s in policy.non_retryable_substrings):
        return True
    status = _extract_status(exc)
    if status is not None and status in policy.non_retryable_statuses:
        return True
    return False


def _default_should_retry(exc: BaseException, policy: RetryPolicy) -> bool:
    if _is_non_retryable(exc, policy):
        return False
    if isinstance(exc, policy.retry_on_exceptions):
        return True
    status = _extract_status(exc)
    if status is not None:
        return status in policy.retryable_statuses
    return True


def _backoff(attempt: int, policy: RetryPolicy) -> float:
    delay = min(policy.max_delay, policy.base_delay * (2 ** (attempt - 1)))
    if policy.jitter > 0:
        delay = max(0.0, delay + random.uniform(-delay * policy.jitter, delay * policy.jitter))
    return delay


def _call_with_retry(fn: Callable, policy: RetryPolicy, label: str):
    last_exc: Optional[BaseException] = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except BaseException as exc:
            last_exc = exc
            if policy.should_retry is not None:
                do_retry = bool(policy.should_retry(exc, attempt))
            else:
                do_retry = _default_should_retry(exc, policy)

            if not do_retry or attempt >= policy.max_attempts:
                raise

            delay = _backoff(attempt, policy)
            logger.warning(
                "%s: attempt %d/%d failed, retrying in %.2fs: %s",
                label, attempt, policy.max_attempts, delay, exc,
            )
            time.sleep(delay)

    raise last_exc  # type: ignore[misc]


class RetryingLLMAdapter:
    def __init__(self, inner: LLMAdapter, policy: RetryPolicy | None = None) -> None:
        self._inner = inner
        self._policy = policy or RetryPolicy()

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def generate(self, batch: list[list[Message]], **kwargs) -> GenerateResult:
        return _call_with_retry(
            lambda: self._inner.generate(batch, **kwargs),
            self._policy,
            f"LLM.generate({self.model})",
        )


class RetryingEmbeddingAdapter:
    def __init__(self, inner: EmbeddingAdapter, policy: RetryPolicy | None = None) -> None:
        self._inner = inner
        self._policy = policy or RetryPolicy()

    @property
    def model(self) -> str:
        return self._inner.model

    @property
    def max_batch_size(self) -> int:
        return self._inner.max_batch_size

    def embed(self, texts: list[str], **kwargs) -> EmbedResult:
        return _call_with_retry(
            lambda: self._inner.embed(texts, **kwargs),
            self._policy,
            f"Embedding.embed({self.model})",
        )
