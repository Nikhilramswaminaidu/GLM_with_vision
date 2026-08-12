#!/usr/bin/env python
"""Live round-trip smoke test for the medical imaging bridge.

Verifies the real path end to end: resolve a medical image, run it through the
modality's adapter + the configured vision backend (Ollama, or any
OpenAI-compatible endpoint), and print the structured findings JSON. Reads
config from `.mcp.json` (same file Claude Code loads); real env overrides.

The medical orchestrator is provider-agnostic — it calls
`llm_client.describe_images`, which routes by `VISION_PROVIDER` — so this
script just applies the resolved env and lets the orchestrator + dispatcher
pick the backend. No provider-specific kwargs are passed here.

Usage:
    python medical_smoke_test.py --image samples/normal_cxr_pa.jpg --modality chest_xray
    python medical_smoke_test.py --image samples/ct_slice_axial.jpg --modality ct_slice
    python medical_smoke_test.py --image samples/fundus_normal.jpg --modality fundus
    python medical_smoke_test.py --url https://.../cxr.png

Exit codes:
    0  success — a StructuredFindings JSON was produced
    2  config problem (missing key, unknown modality)
    3  network/credentials/model error from the backend
    4  image could not be resolved/loaded
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, image_io  # noqa: E402
from medical import adapter as medical_adapter  # noqa: E402
from medical import orchestrator, report  # noqa: E402
import _smoke_common as sc  # noqa: E402


def _bail(code: int, msg: str) -> int:
    return sc.bail(code, msg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live smoke test for the medical imaging bridge.")
    parser.add_argument("--image", help="Local image path (use with --modality).")
    parser.add_argument("--url", dest="url", help="Image URL instead of a local file.")
    parser.add_argument("--question", default=None, help="Optional observational question.")
    parser.add_argument("--max-tokens", type=int, default=config.MEDICAL_MAX_TOKENS)
    parser.add_argument(
        "--modality",
        default="chest_xray",
        choices=["chest_xray", "ct_slice", "fundus"],
        help="Medical imaging modality/adapter to run (default: chest_xray).",
    )
    args = parser.parse_args()

    if not args.image and not args.url:
        return _bail(2, "[smoke] FAIL: provide --image PATH or --url URL.")

    # 0. Resolve .mcp.json + env, apply it to config so the orchestrator +
    #    dispatcher route to the user's chosen provider (ollama default, openai).
    env = sc.resolved_env()
    sc.apply_env(env)
    sc.print_banner(env)
    if (err := sc.validate_key(env)) is not None:
        return _bail(2, err)

    try:
        adapter = medical_adapter.get_adapter(args.modality)
    except Exception as e:
        return _bail(2, f"[smoke] FAIL: {args.modality} adapter not registered: {e}")
    print(f"[smoke] modality : {args.modality}")

    source = args.url or args.image
    print(f"[smoke] image    : {source}")
    try:
        data, _mime = image_io.resolve(source, timeout=30.0, max_bytes=config.MAX_IMAGE_BYTES)
    except FileNotFoundError as e:
        return _bail(4, f"\n[smoke] FAIL: image not found: {e}")
    except (ValueError, ConnectionError) as e:
        return _bail(4, f"\n[smoke] FAIL: could not load image: {e}")
    print(f"[smoke] resolved : {len(data)} bytes")

    # The orchestrator reads the backend through llm_client + config; it takes
    # no provider-specific kwargs (max_tokens/timeout are provider-agnostic).
    findings = orchestrator.run_adapter(
        adapter, data, args.question,
        max_tokens=args.max_tokens, timeout=config.TIMEOUT,
    )
    if findings.parse_error and findings.findings and findings.findings[0].name == "vlm_error":
        return _bail(3, f"\n[smoke] FAIL (network/credentials/model): {findings.findings[0].observation}")

    print("\n[smoke] OK — structured findings:\n")
    print(report.build(findings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())