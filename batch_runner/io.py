"""Manifest reading, JSONL writing, and checkpoint (skip completed ids).

Manifest format: CSV with columns `image_id,path` (extra columns like ground-truth
labels are allowed and ignored in Phase 1). Output: one JSON line per image.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Any

from medical.safety import SAFETY_BANNER


def read_manifest(path: str) -> list[tuple[str, str]]:
    """Return [(image_id, image_path), ...] from a CSV manifest."""
    rows: list[tuple[str, str]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "image_id" not in reader.fieldnames or "path" not in reader.fieldnames:
            raise ValueError(
                "manifest must have 'image_id' and 'path' columns; "
                f"found: {reader.fieldnames}"
            )
        for r in reader:
            rows.append((r["image_id"], r["path"]))
    return rows


def completed_ids(out_path: str) -> set[str]:
    """Return the set of image_ids already present in `out_path` (for resume)."""
    if not os.path.exists(out_path):
        return set()
    ids: set[str] = set()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["image_id"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return ids


def write_result(out_path: str, image_id: str, record: dict[str, Any]) -> None:
    """Append one JSON line for `image_id` to `out_path`."""
    record = {**record, "image_id": image_id}
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def error_record(image_id: str, error: str) -> dict[str, Any]:
    """An error record that still carries the safety banner."""
    return {
        "image_id": image_id,
        "error": f"{error}\n{SAFETY_BANNER}",
        "safety_banner": SAFETY_BANNER,
    }