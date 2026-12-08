"""Thin LLM client. Owner: A.

Reads configuration from environment variables only, so credentials never live in
the repository:

    LLM_API_KEY   API key
    LLM_BASE_URL  OpenAI-compatible base URL
    LLM_MODEL     model identifier

Any missing variable, network failure, timeout or provider error is reported as
``LLMUnavailableError`` so the dialogue layer can fall back to rules instead of
failing the whole request. The API key is never included in messages or logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_TIMEOUT_SEC = 20.0
DEFAULT_MAX_TOKENS = 400
DEFAULT_TEMPERATURE = 0.7

ENV_API_KEY = "LLM_API_KEY"
ENV_BASE_URL = "LLM_BASE_URL"
ENV_MODEL = "LLM_MODEL"


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM cannot be used. Never carries the API key."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved LLM settings. ``api_key`` is excluded from ``repr``."""

    api_key: str
    base_url: str
    model: str
    timeout_sec: float = DEFAULT_TIMEOUT_SEC

    def __repr__(self) -> str:  # pragma: no cover - defensive formatting
        return (
            f"LLMConfig(base_url={self.base_url!r}, model={self.model!r}, "
            f"timeout_sec={self.timeout_sec!r}, api_key=<redacted>)"
        )


def load_config() -> LLMConfig:
    """Build an ``LLMConfig`` from the environment.

    Raises:
        LLMUnavailableError: If any required variable is missing or blank. The
            message names the variable but never echoes its value.
    """
    missing = []
    values = {}
    for name in (ENV_API_KEY, ENV_BASE_URL, ENV_MODEL):
        raw = os.environ.get(name, "").strip()
        if not raw:
            missing.append(name)
        values[name] = raw

    if missing:
        raise LLMUnavailableError(
            "Missing LLM configuration: " + ", ".join(missing)
        )

    return LLMConfig(
        api_key=values[ENV_API_KEY],
        base_url=values[ENV_BASE_URL],
        model=values[ENV_MODEL],
    )


def is_available() -> bool:
    """Return True when the environment holds a complete LLM configuration."""
    try:
        load_config()
    except LLMUnavailableError:
        return False
    return True


def _build_client(config: LLMConfig):
    """Create an OpenAI-compatible client.

    Imported lazily so that the rest of the pipeline works when the optional
    dependency is absent.
    """
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - dependency present in CI
        raise LLMUnavailableError("openai package is not installed") from exc

    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_sec,
    )


def generate(
    prompt: str,
    *,
    config: LLMConfig | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    client=None,
) -> str:
    """Send ``prompt`` to the configured LLM and return the reply text.

    Args:
        prompt: Fully built prompt, see ``interaction/prompt.py``.
        config: Optional pre-resolved config. Loaded from the environment when
            omitted.
        max_tokens: Upper bound on generated tokens.
        temperature: Sampling temperature.
        client: Optional pre-built client, injected for tests. When provided,
            ``config`` is only used for the model name.

    Returns:
        The reply text, stripped of surrounding whitespace.

    Raises:
        ValueError: If ``prompt`` is empty.
        LLMUnavailableError: On missing configuration, network failure, timeout,
            provider error or an empty completion. The message never contains
            the API key.
    """
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")

    resolved = config or load_config()
    active_client = client if client is not None else _build_client(resolved)

    try:
        completion = active_client.chat.completions.create(
            model=resolved.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:
        # Provider and transport errors are collapsed into one recoverable
        # failure so callers have a single branch to handle.
        raise LLMUnavailableError(
            f"LLM request failed: {type(exc).__name__}: {_safe_message(exc)}"
        ) from exc

    text = _extract_text(completion)
    if not text:
        raise LLMUnavailableError("LLM returned an empty completion")
    return text


def _safe_message(exc: Exception) -> str:
    """Return an error message with any credential-like substring removed."""
    message = str(exc)
    key = os.environ.get(ENV_API_KEY, "").strip()
    if key:
        message = message.replace(key, "<redacted>")
    return message[:300]


def _extract_text(completion) -> str:
    """Pull the first message body out of an OpenAI-compatible completion."""
    try:
        choices = completion.choices
    except AttributeError as exc:
        raise LLMUnavailableError("LLM response has no choices") from exc
    if not choices:
        raise LLMUnavailableError("LLM response has no choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        raise LLMUnavailableError("LLM response has no text content")
    return content.strip()
