#!/usr/bin/env python
"""Live round-trip smoke test for the GLM vision bridge.

Verifies the real GLM->Qwen-VL path end to end: resolve an image, base64-encode
it, POST to Ollama (Cloud or local), and print the model's answer. Unlike the
unit tests (which mock Ollama), this hits the network and needs a valid key.

It reads configuration from `.mcp.json` so you only set your key once — the
same file Claude Code loads. Real environment variables override `.mcp.json`,
so `OLLAMA_API_KEY=sk-... python smoke_test.py` works too.

Usage:
    python smoke_test.py                       # uses samples/vision_test.png
    python smoke_test.py --image path/to/x.png
    python smoke_test.py --url https://.../x.png
    python smoke_test.py --question "Read all text in this image."

Exit codes:
    0  success — the model returned a description
    2  config problem (missing/placeholder key, unreachable setup)
    3  network/credentials/model error from Ollama
    4  image could not be resolved/loaded
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

# Allow `python smoke_test.py` from the repo root to import the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, image_io, ollama_client  # noqa: E402

_PLACEHOLDER = "REPLACE_ME"
_REPO_ROOT = Path(__file__).resolve().parent
_MCP_FILE = _REPO_ROOT / ".mcp.json"
_SERVER_NAME = "glm-vision-bridge"


def _load_mcp_env() -> dict[str, str]:
    """Read the `env` block for our server from `.mcp.json`, if present."""
    if not _MCP_FILE.exists():
        return {}
    try:
        data = json.loads(_MCP_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[smoke] warning: could not parse {_MCP_FILE.name}: {e}",
              file=sys.stderr)
        return {}
    return data.get("mcpServers", {}).get(_SERVER_NAME, {}).get("env", {})


def _resolved_config() -> dict[str, str]:
    """Merge `.mcp.json` env (defaults) with the real environment (overrides)."""
    merged = {k: str(v) for k, v in _load_mcp_env().items()}
    # Real environment wins over .mcp.json.
    for key in ("OLLAMA_URL", "OLLAMA_API_KEY", "VISION_MODEL"):
        val = os.environ.get(key)
        if val:
            merged[key] = val
    return merged


def _bail(code: int, msg: str) -> int:
    print(msg)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description="Live smoke test for the GLM vision bridge.")
    parser.add_argument("--image", default="samples/vision_test.png",
                        help="Local image path to describe (default: samples/vision_test.png).")
    parser.add_argument("--url", dest="url",
                        help="Image URL instead of a local file.")
    parser.add_argument("--question", default="What is in this image? Describe it briefly.",
                        help="Question to ask the vision model.")
    parser.add_argument("--max-tokens", type=int, default=config.DEFAULT_MAX_TOKENS,
                        help=f"Max tokens for the answer (default: {config.DEFAULT_MAX_TOKENS}).")
    args = parser.parse_args()

    cfg = _resolved_config()
    ollama_url = cfg.get("OLLAMA_URL", config.OLLAMA_URL)
    api_key = cfg.get("OLLAMA_API_KEY", "")
    model = cfg.get("VISION_MODEL", config.VISION_MODEL)

    print(f"[smoke] endpoint : {ollama_url}")
    print(f"[smoke] model    : {model}")
    if api_key and api_key != _PLACEHOLDER:
        key_desc = f"<set, {len(api_key)} chars>"
    elif api_key == _PLACEHOLDER:
        key_desc = "<placeholder REPLACE_ME>"
    else:
        key_desc = "<missing>"
    print(f"[smoke] key      : {key_desc}")

    if not api_key:
        return _bail(2,
            "\n[smoke] FAIL: OLLAMA_API_KEY is not set.\n"
            "  Put it in .mcp.json (\"OLLAMA_API_KEY\": \"sk-...\") or run:\n"
            "    $env:OLLAMA_API_KEY = \"sk-...\"   (PowerShell)\n"
            "  Get a key at https://ollama.com/settings/keys")
    if api_key == _PLACEHOLDER:
        return _bail(2,
            "\n[smoke] FAIL: OLLAMA_API_KEY is still the placeholder \"REPLACE_ME\".\n"
            "  Edit .mcp.json and replace it with your real key from\n"
            "  https://ollama.com/settings/keys")

    source = args.url if args.url else args.image
    print(f"[smoke] image    : {source}")

    # 1. Resolve the image to bytes.
    try:
        data, _mime = image_io.resolve(
            source, timeout=30.0, max_bytes=config.MAX_IMAGE_BYTES
        )
    except FileNotFoundError as e:
        return _bail(4, f"\n[smoke] FAIL: image not found: {e}")
    except (ValueError, ConnectionError) as e:
        return _bail(4, f"\n[smoke] FAIL: could not load image: {e}")

    print(f"[smoke] resolved : {len(data)} bytes")

    # 2. Ask the vision model.
    image_b64 = base64.b64encode(data).decode("ascii")
    try:
        answer = ollama_client.describe(
            image_b64,
            args.question,
            ollama_url=ollama_url,
            model=model,
            api_key=api_key,
            max_tokens=args.max_tokens,
            timeout=config.TIMEOUT,
        )
    except FileNotFoundError as e:
        # Model tag not available at the endpoint.
        return _bail(3, f"\n[smoke] FAIL (model): {e}")
    except ConnectionError as e:
        # 401/403 (bad key) or unreachable host.
        return _bail(3, f"\n[smoke] FAIL (network/credentials): {e}")
    except Exception as e:  # noqa: BLE001 - surface any other failure plainly
        return _bail(3, f"\n[smoke] FAIL (unexpected {type(e).__name__}): {e}")

    if not answer.strip():
        return _bail(3, "\n[smoke] FAIL: model returned an empty answer.")

    print("\n[smoke] OK — model answered:\n")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())