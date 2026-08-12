"""The shared adapter pipeline used by both the MCP tool and the batch runner.

Flow: adapter.preprocess(bytes) -> [ImageInput]
   -> safety.refuse_or_rewrite(question) + adapter.prompt(question)
   -> llm_client.describe_images([b64...], prompt) -> vlm_text
   -> adapter.parse(vlm_text) -> StructuredFindings

The provider (Ollama-native or OpenAI-compatible) is chosen by VISION_PROVIDER
in config + llm_client; this pipeline is provider-agnostic. This module NEVER
raises: every stage failure becomes a StructuredFindings with `parse_error=True`
and a Finding describing the error, banner always present.
"""

from __future__ import annotations

from vision_bridge import llm_client

from . import safety
from .report import error_findings
from .schema import StructuredFindings


def run_adapter(
    adapter,
    image_bytes: bytes,
    question: str | None = None,
    *,
    max_tokens: int = 2048,
    timeout: float = 120.0,
) -> StructuredFindings:
    name = getattr(adapter, "name", "unknown")

    # 1. Preprocess bytes -> VLM-ready image inputs.
    try:
        images = adapter.preprocess(image_bytes)
    except Exception as e:  # noqa: BLE001 - never raise
        return error_findings(name, "preprocess_error", f"{type(e).__name__}: {e}")
    if not images:
        return error_findings(name, "preprocess_error", "adapter returned no images")

    # 2. Rewrite diagnosis-seeking questions, then build the prompt.
    safe_question, _refused = safety.refuse_or_rewrite(question)
    try:
        prompt_text = adapter.prompt(safe_question)
    except Exception as e:  # noqa: BLE001
        return error_findings(name, "prompt_error", f"{type(e).__name__}: {e}")

    # 3. Ask the VLM via the provider-agnostic dispatcher.
    try:
        vlm_text = llm_client.describe_images(
            [img.b64 for img in images],
            prompt_text,
            max_tokens=max_tokens, timeout=timeout,
        )
    except Exception as e:  # noqa: BLE001
        return error_findings(name, "vlm_error", f"{type(e).__name__}: {e}")

    # 4. Parse VLM text -> structured findings.
    try:
        return adapter.parse(vlm_text)
    except Exception as e:  # noqa: BLE001
        ef = error_findings(name, "parse_error", f"{type(e).__name__}: {e}", free_text=vlm_text)
        return ef