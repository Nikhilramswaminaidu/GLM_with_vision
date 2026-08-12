#!/usr/bin/env python
"""Live round-trip smoke test for the GLM vision bridge.

Verifies the real GLM -> vision-model path end to end: resolve an image,
base64-encode it, POST it to the configured vision backend (Ollama, or any
OpenAI-compatible endpoint), and print the model's answer. Unlike the unit
tests (which mock the backend), this hits the network and needs a valid key.

It reads configuration from `.mcp.json` so you only set your key once — the
same file Claude Code loads. Real environment variables override `.mcp.json`,
so `OLLAMA_API_KEY=sk-... python smoke_test.py` (ollama provider) or
`VISION_API_KEY=sk-... python smoke_test.py` (openai provider) works too.

Routes through `vision_bridge.llm_client` — the same provider dispatcher the
MCP server uses — so this exercises the real code path, including provider
selection via VISION_PROVIDER.

Usage:
    python smoke_test.py                       # uses samples/vision_test.png
    python smoke_test.py --image path/to/x.png
    python smoke_test.py --url https://.../x.png
    python smoke_test.py --question "Read all text in this image."

Exit codes:
    0  success — the model returned a description
    2  config problem (missing/placeholder key, bad provider)
    3  network/credentials/model error from the backend
    4  image could not be resolved/loaded
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

# Allow `python smoke_test.py` from the repo root to import the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, image_io, llm_client  # noqa: E402
import _smoke_common as sc  # noqa: E402


def _bail(code: int, msg: str) -> int:
    return sc.bail(code, msg)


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

    # 0. Resolve .mcp.json + env, apply it to config so the dispatcher routes
    #    to the user's chosen provider (ollama default, or openai).
    env = sc.resolved_env()
    sc.apply_env(env)
    sc.print_banner(env)
    if (err := sc.validate_key(env)) is not None:
        return _bail(2, err)

    source = args.url if args.url else args.image
    print(f"[smoke] image    : {source}")

    # 1. Resolve the image to bytes.
    try:
        data, mime = image_io.resolve(
            source, timeout=30.0, max_bytes=config.MAX_IMAGE_BYTES
        )
    except FileNotFoundError as e:
        return _bail(4, f"\n[smoke] FAIL: image not found: {e}")
    except (ValueError, ConnectionError) as e:
        return _bail(4, f"\n[smoke] FAIL: could not load image: {e}")

    print(f"[smoke] resolved : {len(data)} bytes")

    # 2. Ask the vision model via the provider dispatcher (mime is forwarded
    #    to the OpenAI-compatible path so the data URI is truthful).
    image_b64 = base64.b64encode(data).decode("ascii")
    try:
        answer = llm_client.describe(
            image_b64,
            args.question,
            max_tokens=args.max_tokens,
            timeout=config.TIMEOUT,
            mime=mime,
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