"""Batch runner CLI: run a medical adapter over a dataset manifest.

Usage:
    python -m batch_runner --dataset manifest.csv --modality chest_xray \
        --out report.jsonl --workers 4

Reads Ollama config from vision_bridge.config (same env/.mcp.json the MCP tool uses).
Per-image failures are written as error records and never crash the run.

Exit codes:
    0  success — every pending image was processed; per-image failures (bad
       file, VLM error) are recorded in the JSONL output, not fatal.
    2  config/manifest error — unknown modality or unreadable manifest.

Exit 3 is intentionally NOT used: the orchestrator never raises (every runtime
failure becomes a StructuredFindings error record), so there is no whole-run
runtime-failure path that would warrant a separate exit code.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vision_bridge import config

from medical import adapter as medical_adapter
from medical import orchestrator as medical_orchestrator
from . import io as batch_io

# Indirection points so tests can monkeypatch without touching the real modules.
read_bytes = Path.read_bytes
run_adapter = medical_orchestrator.run_adapter


def _process_one(item, adapter):
    image_id, image_path = item
    try:
        data = read_bytes(Path(image_path))
    except Exception as e:  # noqa: BLE001 - per-image, never crash
        return image_id, None, f"{type(e).__name__}: {e}"
    try:
        findings = run_adapter(
            adapter, data, None,
            ollama_url=config.OLLAMA_URL,
            model=config.VISION_MODEL,
            api_key=config.OLLAMA_API_KEY,
            max_tokens=config.MEDICAL_MAX_TOKENS,
            timeout=config.TIMEOUT,
        )
        return image_id, findings.model_dump(), None
    except Exception as e:  # noqa: BLE001 - per-image, never crash
        return image_id, None, f"{type(e).__name__}: {e}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Batch-run a medical imaging adapter over a manifest.")
    parser.add_argument("--dataset", required=True, help="CSV manifest with columns image_id,path.")
    parser.add_argument("--modality", required=True, help="Adapter name, e.g. chest_xray.")
    parser.add_argument("--out", required=True, help="Output JSONL path (append, resumable).")
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers (default 1).")
    args = parser.parse_args(argv)

    try:
        adapter = medical_adapter.get_adapter(args.modality)
    except Exception as e:  # noqa: BLE001
        print(f"[batch] unknown modality '{args.modality}': {e}", file=sys.stderr)
        return 2

    try:
        rows = batch_io.read_manifest(args.dataset)
    except (OSError, ValueError) as e:
        print(f"[batch] could not read manifest: {e}", file=sys.stderr)
        return 2

    done = batch_io.completed_ids(args.out)
    pending = [(i, p) for i, p in rows if i not in done]
    print(f"[batch] {len(rows)} rows, {len(done)} done, {len(pending)} pending, "
          f"modality={args.modality}, workers={args.workers}", file=sys.stderr)

    if not pending:
        return 0

    if args.workers <= 1:
        for item in pending:
            image_id, record, err = _process_one(item, adapter)
            if err:
                batch_io.write_result(args.out, image_id, batch_io.error_record(image_id, err))
                print(f"[batch] ERROR {image_id}: {err}", file=sys.stderr)
            else:
                batch_io.write_result(args.out, image_id, record)
                print(f"[batch] ok {image_id}", file=sys.stderr)
        return 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(_process_one, item, adapter): item for item in pending}
        for fut in as_completed(futures):
            image_id, record, err = fut.result()
            if err:
                batch_io.write_result(args.out, image_id, batch_io.error_record(image_id, err))
                print(f"[batch] ERROR {image_id}: {err}", file=sys.stderr)
            else:
                batch_io.write_result(args.out, image_id, record)
                print(f"[batch] ok {image_id}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())