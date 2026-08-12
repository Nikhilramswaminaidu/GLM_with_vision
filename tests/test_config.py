"""Tests for the multi-provider config additions.

Provider selection is env-driven. `VISION_PROVIDER` selects the backend
(`ollama` default for back-compat); `VISION_BASE_URL` / `VISION_API_KEY` are
used by the `openai` provider, with `OPENAI_API_KEY` as a convenience fallback.
"""

import importlib

from vision_bridge import config


def test_vision_provider_defaults_to_ollama():
    # Back-compat: a user with an existing Ollama .mcp.json sets no provider var.
    assert config.VISION_PROVIDER == "ollama"


def test_vision_base_url_defaults_to_openai():
    # So a plain OpenAI key "just works" once the user flips VISION_PROVIDER=openai.
    assert config.VISION_BASE_URL == "https://api.openai.com/v1"


def test_vision_api_key_defaults_to_empty(monkeypatch):
    monkeypatch.delenv("VISION_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    importlib.reload(config)
    try:
        assert config.VISION_API_KEY == ""
    finally:
        # Restore the module to its original (env-less) state for other tests.
        importlib.reload(config)


def test_vision_api_key_falls_back_to_openai_api_key(monkeypatch):
    monkeypatch.delenv("VISION_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env-key")
    importlib.reload(config)
    try:
        assert config.VISION_API_KEY == "sk-openai-env-key"
    finally:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        importlib.reload(config)


def test_vision_api_key_prefers_vision_api_key_over_openai(monkeypatch):
    monkeypatch.setenv("VISION_API_KEY", "sk-explicit")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env-key")
    importlib.reload(config)
    try:
        assert config.VISION_API_KEY == "sk-explicit"
    finally:
        monkeypatch.delenv("VISION_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        importlib.reload(config)