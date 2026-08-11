#!/usr/bin/env python
"""Live round-trip smoke test for the medical imaging bridge.

Verifies the real path end to end: resolve a medical image, run it through the
modality's adapter + Ollama Cloud, and print the structured findings JSON.
Reads config from `.mcp.json` (same file Claude Code loads); real env overrides.

Usage:
    python medical_smoke_test.py --image samples/normal_cxr_pa.jpg --modality chest_xray
    python medical_smoke_test.py --image samples/ct_slice_axial.jpg --modality ct_slice
    python medical_smoke_test.py --image samples/fundus_normal.jpg --modality fundus
    python medical_smoke_test.py --url https://.../cxr.png

Exit codes:
    0  success — a StructuredFindings JSON was produced
    2  config problem (missing key)
    3  network/credentials/model error from Ollama
    4  image could not be resolved/loaded
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vision_bridge import config, image_io  # noqa: E402
from medical import adapter as medical_adapter  # noqa: E402
from medical import orchestrator, report  # noqa: E402

_PLACEHOLDER = "REPLACE_ME"
_REPO_ROOT = Path(__file__).resolve().parent
_MCP_FILE = _REPO_ROOT / ".mcp.json"
_SERVER_NAME = "glm-vision-bridge"


def _load_mcp_env() -> dict[str, str]:
    if not _MCP_FILE.exists():
        return {}
    try:
        data = json.loads(_MCP_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"[smoke] warning: could not parse .mcp.json: {e}", file=sys.stderr)
        return {}
    return data.get("mcpServers", {}).get(_SERVER_NAME, {}).get("env", {})


def _resolved_config() -> dict[str, str]:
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

    findings = orchestrator.run_adapter(
        adapter, data, args.question,
        ollama_url=ollama_url, model=model, api_key=api_key,
        max_tokens=args.max_tokens, timeout=config.TIMEOUT,
    )
    if findings.parse_error and findings.findings and findings.findings[0].name == "vlm_error":
        return _bail(3, f"\n[smoke] FAIL (network/credentials/model): {findings.findings[0].observation}")

    print("\n[smoke] OK — structured findings:\n")
    print(report.build(findings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())