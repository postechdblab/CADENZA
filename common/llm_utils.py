"""
common/llm_utils.py
────────────────────────────────
Lotus-free LLM utility helpers.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

logger = logging.getLogger(__name__)


def generate_structure_with_retry(
    lm: Any,
    messages: List[Dict[str, str]],
    parser_func: Callable[[str], Any],
    max_retries: int = 3,
) -> Tuple[Any, str]:
    """Call lm with a message list and parse the response.

    Supports multi-turn conversations: on parse failure, appends the failed
    response and a feedback message before retrying.

    Args:
        lm          : Any object with ``complete(system: str, user: str) -> str``.
        messages    : Initial message list (role/content dicts). Must include at
                      least one user-role message.  A system-role message at
                      index 0 is extracted as the system prompt.
        parser_func : Callable that converts the raw LLM string to a structured
                      value.  Should raise an exception on failure.
        max_retries : Total number of attempts (including the first).

    Returns:
        (parsed, raw_response) on the first successful parse.

    Raises:
        RuntimeError if all retries are exhausted.
    """
    current_messages = [m.copy() for m in messages]

    for attempt in range(max_retries):
        system = ""
        user_parts: List[str] = []

        for msg in current_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system = content
            elif role == "user":
                user_parts.append(content)
            elif role == "assistant":
                user_parts.append(f"[Previous assistant response]:\n{content}")

        user = "\n\n".join(user_parts)
        response = lm.complete(system, user)

        try:
            parsed = parser_func(response)
            return parsed, response

        except Exception as e:
            stripped = response.strip()
            is_truncated = not (stripped.endswith("}") or stripped.endswith("```"))
            error_msg = str(e)
            logger.warning(
                "  [Parse Fail] Attempt %d/%d: %s (Truncated: %s)",
                attempt + 1, max_retries, error_msg, is_truncated,
            )

            if attempt == max_retries - 1:
                break

            if is_truncated:
                feedback = (
                    "Your response was truncated because it exceeded the token limit. "
                    "Please restart from scratch and be more concise. "
                    "Do NOT handle exceptions inside the code to save space if needed."
                )
            else:
                feedback = (
                    "Your response failed to parse correctly. "
                    f"Parser Error: {error_msg}\n"
                    "Please fix the format syntax and strictly follow the output structure guidelines."
                )

            current_messages.append({"role": "assistant", "content": response})
            current_messages.append({"role": "user", "content": feedback})

    raise RuntimeError(f"Failed to generate valid structure after {max_retries} attempts.")
