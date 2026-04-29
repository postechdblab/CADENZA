"""
adapters/pricing.py
────────────────────
Token-to-USD cost estimation for LLM and embedding models.

Pricing table is matched by substring (first match wins), so more specific
model names must appear before general ones.
"""
from __future__ import annotations

# (model_substring, prompt_$/1M, completion_$/1M)
#
# Audio-preview models charge audio tokens at a much higher rate than
# text. The OpenAI usage object reports a single ``prompt_tokens`` count
# that includes both audio and text, so without per-token-type splitting
# we use the audio rate (the dominant component of audio-preview prompts)
# as a conservative blended estimate. This matches the manual correction
# the palimpzest runner applies (``_AUDIO_MODEL_RATES``).
# These audio entries MUST sit above ``gpt-4o-mini`` / ``gpt-4o`` because
# substring match is first-wins.
_PRICING_PER_1M: list[tuple[str, float, float]] = [
    ("gpt-4o-mini-audio-preview", 10.00,  20.00),
    ("gpt-4o-audio-preview",      40.00,  80.00),
    ("gpt-audio-mini",            10.00,  20.00),
    ("gpt-audio",                 40.00,  80.00),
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


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int = 0) -> float:
    """Estimate USD cost from token counts and model name."""
    model_lower = model.lower()
    for substring, prompt_rate, completion_rate in _PRICING_PER_1M:
        if substring in model_lower:
            return (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000
    return 0.0
