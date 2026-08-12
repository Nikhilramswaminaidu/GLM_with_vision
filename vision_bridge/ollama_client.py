"""Thin client around Ollama's `/api/chat` for a Qwen2.5-VL vision model.

Sends one user message containing the question and one or more base64 images
(single-image via `describe`, multi-image / tiles via `describe_images`),
and returns the assistant's text content.

Ollama `/api/chat` response shape (stream=false):
    {
        "message": {"role": "assistant", "content": "...", "thinking": "..."},
        "done": true,
        ...
    }

Reasoning models (qwen3, deepseek-r1, ...) put their chain-of-thought in
`message.thinking` and the final answer in `message.content`. Under a tight
``num_predict`` they can spend the whole budget on ``thinking`` and return
empty ``content`` (``done_reason="length"``). We send ``"think": False`` so they
answer directly, and fall back to ``thinking`` when ``content`` is empty.

A 404 typically means the model hasn't been pulled; we surface that as a
FileNotFoundError so the tool layer can tell GLM exactly what to run.
"""

from __future__ import annotations

import requests


def _chat(
    images: list[str],
    question: str,
    *,
    ollama_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> str:
    """POST one user message (with `images`) to Ollama `/api/chat`, return text."""
    url = ollama_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": question, "images": images}
        ],
        "stream": False,
        "options": {"num_predict": max_tokens},
        # Reasoning models (qwen3, deepseek-r1, ...) spend the whole num_predict
        # budget on `thinking` and hit done_reason="length" before emitting any
        # `content`, so the bridge returned "". Disabling think makes them
        # answer directly. Ignored by non-reasoning backends.
        "think": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    except requests.RequestException as e:
        raise ConnectionError(
            f"Ollama not reachable at {ollama_url} ({e}). "
            f"For Ollama Cloud check OLLAMA_API_KEY and your network; "
            f"for local Ollama run `ollama serve`."
        ) from e

    if resp.status_code in (401, 403):
        raise ConnectionError(
            f"Ollama rejected credentials (HTTP {resp.status_code}) at {ollama_url}. "
            f"Check that OLLAMA_API_KEY is set and valid."
        )

    if resp.status_code == 404:
        try:
            msg = resp.json().get("error", resp.text)
        except ValueError:
            msg = resp.text
        raise FileNotFoundError(
            f"model '{model}' not available at {ollama_url} ({msg}). "
            f"Cloud model names can differ from local ones (e.g. a '-cloud' "
            f"suffix); check your Ollama model library for the exact name."
        )

    if resp.status_code != 200:
        raise RuntimeError(
            f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
        )

    try:
        data = resp.json()
    except ValueError as e:
        raise RuntimeError(f"Ollama returned a non-JSON response: {e}") from e

    msg = data.get("message") or {}
    content = msg.get("content", "")
    if content is None:
        content = ""
    # Safety net for reasoning models that ignore `think:false` (or older
    # Ollama versions that don't honour it): if they emitted the answer only in
    # the `thinking` field with empty `content`, fall back to it so the bridge
    # returns the description instead of "".
    if not content.strip():
        thinking = msg.get("thinking", "")
        if thinking:
            content = thinking
    return content


def describe(
    image_b64: str,
    question: str,
    *,
    ollama_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> str:
    """Ask the vision model about a single base64 image. Returns its text answer."""
    return _chat(
        [image_b64], question,
        ollama_url=ollama_url, model=model, api_key=api_key,
        max_tokens=max_tokens, timeout=timeout,
    )


def describe_images(
    images: list[str],
    question: str,
    *,
    ollama_url: str,
    model: str,
    api_key: str = "",
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> str:
    """Ask the vision model about one or more base64 images (tiles/slices)."""
    if not images:
        raise ValueError("describe_images requires at least one image")
    return _chat(
        images, question,
        ollama_url=ollama_url, model=model, api_key=api_key,
        max_tokens=max_tokens, timeout=timeout,
    )