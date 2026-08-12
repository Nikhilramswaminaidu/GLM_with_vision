"""Provider dispatcher: routes vision calls to the right backend by config.

``VISION_PROVIDER`` selects the backend (read at call time so tests/users can
flip it without re-importing):

- ``ollama`` (default) -> ``ollama_client`` reading ``OLLAMA_URL`` /
  ``OLLAMA_API_KEY``. Back-compat: an existing Ollama ``.mcp.json`` keeps working.
- ``openai`` -> ``openai_client`` (OpenAI-compatible ``/v1/chat/completions``)
  reading ``VISION_BASE_URL`` / ``VISION_API_KEY``. Covers OpenAI, OpenRouter,
  Together, Groq, Mistral, Azure OpenAI, and local OpenAI-compatible servers.

Both backends share the same typed-exception contract (ConnectionError /
FileNotFoundError / RuntimeError), so the dispatcher preserves it across the
hop and the tool layer's ``Vision bridge error:`` mapping is unchanged.

Callers pass only ``max_tokens``, ``timeout``, and ``mime`` (mime is forwarded
to the OpenAI client for a truthful data URI; the Ollama client ignores it).
``model`` / ``base_url`` / ``api_key`` are pulled from config here so call sites
don't carry provider-specific plumbing.
"""

from __future__ import annotations

from . import config, ollama_client, openai_client

_OLLAMA = "ollama"
_OPENAI = "openai"


def _provider() -> str:
    return (config.VISION_PROVIDER or _OLLAMA).strip().lower()


def describe(
    image_b64: str,
    question: str,
    *,
    max_tokens: int | None = None,
    timeout: float | None = None,
    mime: str = "image/png",
) -> str:
    """Ask the configured vision backend about a single base64 image."""
    if max_tokens is None:
        max_tokens = config.DEFAULT_MAX_TOKENS
    if timeout is None:
        timeout = config.TIMEOUT

    p = _provider()
    if p == _OLLAMA:
        return ollama_client.describe(
            image_b64, question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if p == _OPENAI:
        return openai_client.describe(
            image_b64, question,
            base_url=config.VISION_BASE_URL,
            model=config.VISION_MODEL,
            api_key=config.VISION_API_KEY,
            max_tokens=max_tokens,
            timeout=timeout,
            mime=mime,
        )
    raise RuntimeError(
        f"Unknown VISION_PROVIDER '{config.VISION_PROVIDER}'. "
        f"Use '{_OLLAMA}' or '{_OPENAI}'."
    )


def describe_images(
    images: list[str],
    question: str,
    *,
    max_tokens: int | None = None,
    timeout: float | None = None,
    mime: str = "image/png",
) -> str:
    """Ask the configured vision backend about one or more base64 images."""
    if max_tokens is None:
        max_tokens = config.DEFAULT_MAX_TOKENS
    if timeout is None:
        timeout = config.TIMEOUT

    p = _provider()
    if p == _OLLAMA:
        return ollama_client.describe_images(
            images, question,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    if p == _OPENAI:
        return openai_client.describe_images(
            images, question,
            base_url=config.VISION_BASE_URL,
            model=config.VISION_MODEL,
            api_key=config.VISION_API_KEY,
            max_tokens=max_tokens,
            timeout=timeout,
            mime=mime,
        )
    raise RuntimeError(
        f"Unknown VISION_PROVIDER '{config.VISION_PROVIDER}'. "
        f"Use '{_OLLAMA}' or '{_OPENAI}'."
    )