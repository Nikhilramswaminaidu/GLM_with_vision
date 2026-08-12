"""Shared helpers for the live smoke-test scripts.

The smoke scripts run outside Claude Code's spawn, so the module-level
``vision_bridge.config`` only carries defaults at import time. These helpers
load the ``env`` block from ``.mcp.json`` (the same file Claude Code loads),
let real environment variables override it, apply the merged values to
``os.environ``, and reload ``vision_bridge.config`` so the provider dispatcher
(``llm_client``) sees the user's chosen backend — Ollama or any
OpenAI-compatible endpoint — exactly as Claude Code would at spawn.

Provider-aware credential handling: the ``ollama`` provider needs
``OLLAMA_API_KEY``; the ``openai`` provider needs ``VISION_API_KEY`` (with an
``OPENAI_API_KEY`` fallback so a user who already has that in their environment
gets it for free). The endpoint shown in the ``[smoke]`` banner also follows
the provider. Centralizing this here keeps the three smoke scripts from
drifting out of sync with the dispatcher again — which is how
``medical_smoke_test.py`` ended up passing Ollama kwargs the orchestrator no
longer accepts.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

from vision_bridge import config as _config  # imported for reload()

_PLACEHOLDER = "REPLACE_ME"
_REPO_ROOT = Path(__file__).resolve().parent
_MCP_FILE = _REPO_ROOT / ".mcp.json"
_SERVER_NAME = "glm-vision-bridge"

# Every env var that affects a live run. Read from .mcp.json, overridden by the
# real environment, then applied so a reloaded `config` reflects the setup.
_PROVIDER_ENV_KEYS = (
    "VISION_PROVIDER",
    "OLLAMA_URL", "OLLAMA_API_KEY",
    "VISION_BASE_URL", "VISION_API_KEY", "OPENAI_API_KEY",
    "VISION_MODEL", "VISION_MAX_TOKENS", "VISION_TIMEOUT",
    "MEDICAL_MAX_TOKENS",
)

# Env vars the openai provider may read for its key (first non-empty wins),
# mirroring the fallback order in vision_bridge/config.py.
_OPENAI_KEY_FALLBACKS = ("VISION_API_KEY", "OPENAI_API_KEY")

_OLLAMA = "ollama"
_OPENAI = "openai"


def load_mcp_env() -> dict[str, str]:
    """Read the ``env`` block for our server from ``.mcp.json``, if present."""
    if not _MCP_FILE.exists():
        return {}
    try:
        data = json.loads(_MCP_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[smoke] warning: could not parse {_MCP_FILE.name}: {e}",
              file=sys.stderr)
        return {}
    return {k: str(v) for k, v in
            data.get("mcpServers", {}).get(_SERVER_NAME, {}).get("env", {}).items()}


def resolved_env() -> dict[str, str]:
    """``.mcp.json`` env (defaults) merged with the real environment (overrides)."""
    merged = load_mcp_env()
    for key in _PROVIDER_ENV_KEYS:
        val = os.environ.get(key)
        if val:
            merged[key] = val
    return merged


def apply_env(env: dict[str, str]) -> None:
    """Apply merged env to ``os.environ`` and reload ``config`` so the
    dispatcher (``llm_client``) reads the user's provider/key/endpoint at call
    time. ``importlib.reload`` mutates the existing module object in place, so
    every ``config.X`` lookup (in ``llm_client`` and the medical orchestrator)
    sees the new values without re-importing."""
    for k, v in env.items():
        os.environ[k] = v
    importlib.reload(_config)


def provider(env: dict[str, str]) -> str:
    """The active backend, lowercased. Defaults to ``ollama`` (back-compat)."""
    return (env.get("VISION_PROVIDER") or _OLLAMA).strip().lower()


def api_key_for(env: dict[str, str]) -> str:
    """The credential the active provider needs (empty if missing/placeholder)."""
    if provider(env) == _OPENAI:
        for key in _OPENAI_KEY_FALLBACKS:
            val = env.get(key, "")
            if val:
                return val
        return ""
    return env.get("OLLAMA_API_KEY", "")


def endpoint_for(env: dict[str, str]) -> str:
    """Human-readable endpoint for the active provider, for the ``[smoke]`` banner."""
    if provider(env) == _OPENAI:
        return env.get("VISION_BASE_URL", _config.VISION_BASE_URL)
    return env.get("OLLAMA_URL", _config.OLLAMA_URL)


def print_banner(env: dict[str, str]) -> str:
    """Print the ``[smoke]`` provider/model/key banner; return the resolved api key."""
    key = api_key_for(env)
    print(f"[smoke] provider : {provider(env)}")
    print(f"[smoke] endpoint : {endpoint_for(env)}")
    print(f"[smoke] model    : {env.get('VISION_MODEL', _config.VISION_MODEL)}")
    if key and key != _PLACEHOLDER:
        key_desc = f"<set, {len(key)} chars>"
    elif key == _PLACEHOLDER:
        key_desc = "<placeholder REPLACE_ME>"
    else:
        key_desc = "<missing>"
    print(f"[smoke] key      : {key_desc}")
    return key


def validate_key(env: dict[str, str]) -> str | None:
    """Return an error message if the active provider's key is missing/placeholder,
    else ``None``."""
    p = provider(env)
    key = api_key_for(env)
    if not key:
        if p == _OPENAI:
            return (
                "\n[smoke] FAIL: VISION_API_KEY is not set for the openai provider.\n"
                "  Put it in .mcp.json (\"VISION_API_KEY\": \"sk-...\") or run:\n"
                "    $env:VISION_API_KEY = \"sk-...\"   (PowerShell)\n"
                "  (OPENAI_API_KEY is accepted as a fallback.)"
            )
        return (
            "\n[smoke] FAIL: OLLAMA_API_KEY is not set.\n"
            "  Put it in .mcp.json (\"OLLAMA_API_KEY\": \"sk-...\") or run:\n"
            "    $env:OLLAMA_API_KEY = \"sk-...\"   (PowerShell)\n"
            "  Get a key at https://ollama.com/settings/keys"
        )
    if key == _PLACEHOLDER:
        return (
            "\n[smoke] FAIL: the API key is still the placeholder \"REPLACE_ME\".\n"
            "  Edit .mcp.json and replace it with your real key."
        )
    return None


def bail(code: int, msg: str) -> int:
    print(msg)
    return code