#!/usr/bin/env python
"""Live round-trip smoke test for describe_video.

Verifies the real GLM -> Qwen-VL video path end to end: sample N evenly-spaced
frames from a local video, base64-encode them, POST them to Ollama (Cloud or
local) in one ``describe_images`` call with a sequence-aware prompt, and print
the model's time-ordered narrative. Unlike the unit tests (which mock Ollama),
this hits the network and needs a valid key.

It reads configuration from ``.mcp.json`` so you only set your key once — the
same file Claude Code loads. Real environment variables override ``.mcp.json``,
so ``$env:OLLAMA_API_KEY = "sk-..."; python video_smoke_test.py`` works too.

Mirrors ``smoke_test.py`` / ``medical_smoke_test.py``: it calls the low-level
``sample_video.extract_frames_bytes`` + ``ollama_client.describe_images`` with
explicitly-resolved config (the MCP-server functions read the module-level
``config`` object, which only carries the key when Claude Code injects it at
spawn — not when this CLI runs).

Usage:
    python video_smoke_test.py --video samples/ui_interaction.mp4
    python video_smoke_test.py --video samples/ui_interaction.mp4 --n 6
    python video_smoke_test.py --video path/to/clip.mp4 --question "Summarize the user flow."

Exit codes:
    0  success — the model returned a narrative
    2  config problem (missing/placeholder key)
    3  network/credentials/model error from Ollama
    4  video could not be loaded (opencv missing, file not found, unreadable)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

# Allow `python video_smoke_test.py` from the repo root to import the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, ollama_client  # noqa: E402
from tools import sample_video  # noqa: E402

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
    for key in ("OLLAMA_URL", "OLLAMA_API_KEY", "VISION_MODEL"):
        val = os.environ.get(key)
        if val:
            merged[key] = val
    return merged


def _bail(code: int, msg: str) -> int:
    print(msg)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description="Live smoke test for describe_video.")
    parser.add_argument("--video", required=True, help="Path to a local video file.")
    parser.add_argument("--question", default=config.DEFAULT_VIDEO_QUESTION,
                        help="Question for the vision model (default: sequence-aware UI prompt).")
    parser.add_argument("--n", type=int, default=8,
                        help=f"Number of frames to sample, clamped to [1, {config.VIDEO_MAX_FRAMES}] (default 8).")
    parser.add_argument("--max-tokens", type=int, default=config.DEFAULT_MAX_TOKENS,
                        help=f"Max tokens for the narrative (default: {config.DEFAULT_MAX_TOKENS}).")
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

    n = max(1, min(args.n, config.VIDEO_MAX_FRAMES))
    print(f"[smoke] video    : {args.video}")
    print(f"[smoke] frames   : {n}")

    # 1. Sample evenly-spaced frames as in-memory PNG bytes.
    try:
        frame_bytes = sample_video.extract_frames_bytes(args.video, n)
    except FileNotFoundError as e:
        return _bail(4, f"\n[smoke] FAIL: video not found: {e}")
    except RuntimeError as e:
        # opencv missing, can't open, 0 frames, or no frame read.
        return _bail(4, f"\n[smoke] FAIL: could not read video: {e}")

    print(f"[smoke] sampled  : {len(frame_bytes)} frames -> "
          f"{sum(len(f) for f in frame_bytes)} bytes total")

    # 2. Encode and ask Qwen-VL about all frames in ONE call so it can reason
    #    across the sequence (order, motion, state changes).
    images = [base64.b64encode(f).decode("ascii") for f in frame_bytes]
    try:
        answer = ollama_client.describe_images(
            images, args.question,
            ollama_url=ollama_url, model=model, api_key=api_key,
            max_tokens=args.max_tokens, timeout=config.TIMEOUT,
        )
    except FileNotFoundError as e:
        return _bail(3, f"\n[smoke] FAIL (model): {e}")
    except ConnectionError as e:
        return _bail(3, f"\n[smoke] FAIL (network/credentials): {e}")
    except Exception as e:  # noqa: BLE001 - surface any other failure plainly
        return _bail(3, f"\n[smoke] FAIL (unexpected {type(e).__name__}): {e}")

    if not answer.strip():
        return _bail(3, "\n[smoke] FAIL: model returned an empty answer.")

    print("\n[smoke] OK — model narrative:\n")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())