"""Tests for the provider-aware smoke-test helpers in ``_smoke_common``.

These cover the pure, no-network logic: provider selection, per-provider
credential resolution (incl. the ``OPENAI_API_KEY`` fallback), endpoint
display, and key validation. The helpers also reload ``vision_bridge.config``
from ``os.environ``; we isolate that with ``monkeypatch`` + ``importlib.reload``
and restore the module afterward.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import _smoke_common as sc  # noqa: E402
from vision_bridge import config as _config  # noqa: E402


def test_provider_defaults_to_ollama():
    assert sc.provider({}) == "ollama"
    assert sc.provider({"VISION_PROVIDER": ""}) == "ollama"


def test_provider_openai_case_insensitive():
    assert sc.provider({"VISION_PROVIDER": "OpenAI"}) == "openai"
    assert sc.provider({"VISION_PROVIDER": "  OPENAI  "}) == "openai"


def test_api_key_for_ollama_reads_ollama_key():
    env = {"VISION_PROVIDER": "ollama", "OLLAMA_API_KEY": "sk-ollama"}
    assert sc.api_key_for(env) == "sk-ollama"


def test_api_key_for_openai_reads_vision_key_first():
    env = {"VISION_PROVIDER": "openai",
           "VISION_API_KEY": "sk-vision", "OPENAI_API_KEY": "sk-openai"}
    assert sc.api_key_for(env) == "sk-vision"


def test_api_key_for_openai_falls_back_to_openai_key():
    env = {"VISION_PROVIDER": "openai", "OPENAI_API_KEY": "sk-openai"}
    assert sc.api_key_for(env) == "sk-openai"


def test_api_key_for_openai_missing_returns_empty():
    assert sc.api_key_for({"VISION_PROVIDER": "openai"}) == ""


def test_api_key_for_openai_ignores_ollama_key():
    env = {"VISION_PROVIDER": "openai", "OLLAMA_API_KEY": "sk-ollama"}
    assert sc.api_key_for(env) == ""


def test_endpoint_for_ollama():
    env = {"VISION_PROVIDER": "ollama", "OLLAMA_URL": "http://localhost:11434"}
    assert sc.endpoint_for(env) == "http://localhost:11434"


def test_endpoint_for_openai():
    env = {"VISION_PROVIDER": "openai",
           "VISION_BASE_URL": "https://openrouter.ai/api/v1"}
    assert sc.endpoint_for(env) == "https://openrouter.ai/api/v1"


def test_validate_key_ok_when_present():
    assert sc.validate_key({"VISION_PROVIDER": "ollama",
                            "OLLAMA_API_KEY": "sk-real"}) is None
    assert sc.validate_key({"VISION_PROVIDER": "openai",
                            "VISION_API_KEY": "sk-real"}) is None


def test_validate_key_missing_messages_differ_per_provider():
    ollama_msg = sc.validate_key({"VISION_PROVIDER": "ollama"})
    openai_msg = sc.validate_key({"VISION_PROVIDER": "openai"})
    assert ollama_msg is not None and "OLLAMA_API_KEY" in ollama_msg
    assert openai_msg is not None and "VISION_API_KEY" in openai_msg
    assert ollama_msg != openai_msg


def test_validate_key_placeholder_rejected_for_both_providers():
    ollama_msg = sc.validate_key({"VISION_PROVIDER": "ollama",
                                  "OLLAMA_API_KEY": "REPLACE_ME"})
    openai_msg = sc.validate_key({"VISION_PROVIDER": "openai",
                                  "VISION_API_KEY": "REPLACE_ME"})
    assert ollama_msg is not None and "REPLACE_ME" in ollama_msg
    assert openai_msg is not None and "REPLACE_ME" in openai_msg


def test_print_banner_returns_resolved_key(capsys):
    env = {"VISION_PROVIDER": "openai", "VISION_API_KEY": "sk-real",
           "VISION_BASE_URL": "https://api.openai.com/v1",
           "VISION_MODEL": "gpt-4o"}
    key = sc.print_banner(env)
    out = capsys.readouterr().out
    assert key == "sk-real"
    assert "provider : openai" in out
    assert "endpoint : https://api.openai.com/v1" in out
    assert "model    : gpt-4o" in out
    assert "<set" in out


def test_print_banner_shows_missing_key(capsys):
    key = sc.print_banner({"VISION_PROVIDER": "ollama"})
    out = capsys.readouterr().out
    assert key == ""
    assert "<missing>" in out


def test_apply_env_reloads_config(monkeypatch):
    # A provider switch via apply_env must be visible to a reloaded config.
    env = {"VISION_PROVIDER": "openai",
           "VISION_BASE_URL": "https://openrouter.ai/api/v1",
           "VISION_API_KEY": "sk-or-123",
           "VISION_MODEL": "gpt-4o"}
    try:
        sc.apply_env(env)
        assert _config.VISION_PROVIDER == "openai"
        assert _config.VISION_BASE_URL == "https://openrouter.ai/api/v1"
        assert _config.VISION_API_KEY == "sk-or-123"
        assert _config.VISION_MODEL == "gpt-4o"
    finally:
        # Restore config to the import-time (env-less) defaults for other tests.
        import os
        for k in ("VISION_PROVIDER", "VISION_BASE_URL", "VISION_API_KEY",
                  "VISION_MODEL"):
            monkeypatch.delenv(k, raising=False)
        importlib.reload(_config)