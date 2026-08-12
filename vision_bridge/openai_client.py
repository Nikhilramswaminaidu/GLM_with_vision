"""Thin client around an OpenAI-compatible ``/v1/chat/completions`` vision endpoint.

Sends one user message containing the question as text and one or more
base64 images as ``image_url`` content blocks (single-image via ``describe``,
multi-image / tiles / video frames via ``describe_images``), and returns the
assistant's text content.

This speaks the OpenAI Chat Completions vision format, which many providers
implement: OpenAI (``https://api.openai.com/v1``), OpenRouter, Together, Groq,
Mistral, Azure OpenAI, and local OpenAI-compatible servers (Ollama's
``/v1`` endpoint, vLLM, LM Studio). Set ``VISION_BASE_URL`` to the provider's
``/v1`` root.

OpenAI Chat Completions response shape:
    {"choices": [{"message": {"role": "assistant", "content": "..."}, ...}], ...}

Mirrors ``ollama_client``'s typed-exception contract so the tool layer can map
every failure to a ``Vision bridge error:`` string the same way:
- ``ConnectionError`` — endpoint unreachable, or HTTP 401/403 (bad credentials).
- ``FileNotFoundError`` — HTTP 404 (model not available at this endpoint).
- ``RuntimeError`` — any other non-200 status or a non-JSON body.
"""

from __future__ import annotations

import requests


def _content_blocks(images: list[str], question: str, mime: str) -> list[dict]:
    """Build the OpenAI multimodal user content: one text block + N image blocks."""
    blocks: list[dict] = [{"type": "text", "text": question}]
    for b64 in images:
        blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })
    return blocks


def _chat(
    images: list[str],
    question: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
    mime: str = "image/png",
) -> str:
    """POST one user message (with ``image_url`` blocks) to a chat/completions
    endpoint, return the assistant text."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": _content_blocks(images, question, mime)}
        ],
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise ConnectionError(
            f"OpenAI-compatible endpoint not reachable at {base_url} ({e}). "
            f"Check VISION_BASE_URL, your API key, and your network."
        ) from e

    if resp.status_code in (401, 403):
        raise ConnectionError(
            f"OpenAI-compatible endpoint rejected credentials (HTTP {resp.status_code}) "
            f"at {base_url}. Check that VISION_API_KEY is set and valid."
        )

    if resp.status_code == 404:
        try:
            err = resp.json()
            msg = err.get("error", {}).get("message", err.get("error", resp.text)) \
                if isinstance(err, dict) else resp.text
        except ValueError:
            msg = resp.text
        raise FileNotFoundError(
            f"model '{model}' not available at {base_url} ({msg}). "
            f"Check the model name against your provider's model list."
        )

    if resp.status_code != 200:
        raise RuntimeError(
            f"OpenAI-compatible endpoint returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    try:
        data = resp.json()
    except ValueError as e:
        raise RuntimeError(f"OpenAI-compatible endpoint returned a non-JSON response: {e}") from e

    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    if content is None:
        content = ""
    # Safety net for reasoning models routed via OpenAI-compatible endpoints
    # (OpenRouter -> qwen3 / deepseek-r1, DeepSeek's own API, etc.): they may
    # emit the answer in a separate reasoning field and leave `content` empty
    # (or fill it only after reasoning, which a tight max_tokens can truncate).
    # Field name differs by provider: DeepSeek uses `reasoning_content`, some
    # OpenRouter models expose `reasoning`.
    if not content.strip():
        for reasoning_key in ("reasoning_content", "reasoning"):
            reasoning = msg.get(reasoning_key, "")
            if reasoning:
                content = reasoning
                break
    return content


def describe(
    image_b64: str,
    question: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
    mime: str = "image/png",
) -> str:
    """Ask the vision model about a single base64 image. Returns its text answer."""
    return _chat(
        [image_b64], question,
        base_url=base_url, model=model, api_key=api_key,
        max_tokens=max_tokens, timeout=timeout, mime=mime,
    )


def describe_images(
    images: list[str],
    question: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
    mime: str = "image/png",
) -> str:
    """Ask the vision model about one or more base64 images (tiles/slices/frames)."""
    if not images:
        raise ValueError("describe_images requires at least one image")
    return _chat(
        images, question,
        base_url=base_url, model=model, api_key=api_key,
        max_tokens=max_tokens, timeout=timeout, mime=mime,
    )