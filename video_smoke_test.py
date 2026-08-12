#!/usr/bin/env python
"""Live round-trip smoke test for describe_video.

Verifies the real GLM -> vision-model video path end to end: sample N
evenly-spaced frames from a local video, base64-encode them, POST them to the
configured vision backend (Ollama, or any OpenAI-compatible endpoint) in one
``describe_images`` call with a sequence-aware prompt, and print the model's
time-ordered narrative. Unlike the unit tests (which mock the backend), this
hits the network and needs a valid key.

It reads configuration from ``.mcp.json`` so you only set your key once — the
same file Claude Code loads. Real environment variables override ``.mcp.json``,
so ``$env:OLLAMA_API_KEY = "sk-..."; python video_smoke_test.py`` (ollama
provider) or ``$env:VISION_API_KEY = "sk-..."; python video_smoke_test.py``
(openai provider) works too.

Routes through ``vision_bridge.llm_client`` — the same provider dispatcher the
MCP server uses — mirroring ``smoke_test.py`` / ``medical_smoke_test.py`` but
for the multi-image (video-frames) path.

Usage:
    python video_smoke_test.py --video samples/ui_interaction.mp4
    python video_smoke_test.py --video samples/ui_interaction.mp4 --n 6
    python video_smoke_test.py --video path/to/clip.mp4 --question "Summarize the user flow."

Exit codes:
    0  success — the model returned a narrative
    2  config problem (missing/placeholder key, bad provider)
    3  network/credentials/model error from the backend
    4  video could not be loaded (opencv missing, file not found, unreadable)
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

# Allow `python video_smoke_test.py` from the repo root to import the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, llm_client  # noqa: E402
from tools import sample_video  # noqa: E402
import _smoke_common as sc  # noqa: E402


def _bail(code: int, msg: str) -> int:
    return sc.bail(code, msg)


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

    # 0. Resolve .mcp.json + env, apply it to config so the dispatcher routes
    #    to the user's chosen provider (ollama default, or openai).
    env = sc.resolved_env()
    sc.apply_env(env)
    sc.print_banner(env)
    if (err := sc.validate_key(env)) is not None:
        return _bail(2, err)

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

    # 2. Encode and ask the vision model about all frames in ONE call so it
    #    can reason across the sequence (order, motion, state changes). Frames
    #    are PNG bytes, so mime=image/png is truthful for the OpenAI path.
    images = [base64.b64encode(f).decode("ascii") for f in frame_bytes]
    try:
        answer = llm_client.describe_images(
            images, args.question,
            max_tokens=args.max_tokens, timeout=config.TIMEOUT,
            mime="image/png",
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