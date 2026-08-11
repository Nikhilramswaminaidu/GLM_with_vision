"""Shared helpers for the 2D medical adapters.

`resize_long_edge` downscales an image preserving aspect ratio (no upscaling).
`parse_findings_json` extracts a JSON array of findings from VLM free text into
a `StructuredFindings`, applying safety defaults. Both are used by chest_xray,
ct_slice, and fundus so the parse contract and resize behavior stay identical
across adapters. No adapter subclassing — composition only.
"""

from __future__ import annotations

import json
import re

from PIL import Image

from ..schema import Finding, StructuredFindings
from ..safety import SAFETY_BANNER

_DEFAULT_CONFIDENCE = "low - UNVALIDATED, not a probability"


def resize_long_edge(img: Image.Image, max_long: int = 1024) -> Image.Image:
    """Downscale `img` so its long edge is <= `max_long`, preserving aspect ratio.

    Never upscales. Returns the same image object when already small enough.
    """
    w, h = img.size
    scale = max_long / max(w, h)
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def parse_findings_json(vlm_text: str, modality: str, adapter: str) -> StructuredFindings:
    """Parse a VLM response into a `StructuredFindings`.

    Expects a JSON array of finding objects. A valid `[]` means "no findings"
    and is NOT a parse error. Decode failure / non-list / no array matched ->
    a single `parse_error` finding with `parse_error=True`. The safety banner is
    always stamped.
    """
    text = vlm_text or ""
    findings: list[Finding] = []
    parse_error = False
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            raw = json.loads(match.group(0))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict):
                        continue
                    findings.append(Finding(
                        name=str(item.get("name", "observation")),
                        location=item.get("location"),
                        observation=str(item.get("observation", "")),
                        confidence_note=str(item.get("confidence_note", _DEFAULT_CONFIDENCE)),
                        differential=list(item.get("differential", []) or []),
                    ))
            else:
                parse_error = True
        except (json.JSONDecodeError, ValueError, TypeError):
            parse_error = True
    else:
        parse_error = True

    if parse_error and not findings:
        findings = [Finding(
            name="parse_error",
            observation=text or "(empty VLM response)",
            confidence_note="n/a",
        )]

    return StructuredFindings(
        modality=modality,
        adapter=adapter,
        findings=findings,
        free_text_report=text,
        safety_banner=SAFETY_BANNER,
        parse_error=parse_error,
    )