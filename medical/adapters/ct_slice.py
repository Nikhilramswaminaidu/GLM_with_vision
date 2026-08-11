"""CT slice adapter (v1) — a single 2D CT slice.

Preprocessing: grayscale (CT is inherently grayscale), resize the long edge to
<=1024 px preserving aspect ratio (no upscaling). A single ImageInput. v1
treats the input as an already-rendered 2D image (PNG/JPG); intensity windowing
(lung/mediastinum/bone) is deferred to v2 with DICOM. Parsing delegates to the
shared parse_findings_json helper. The prompt is observational only.
"""

from __future__ import annotations

import base64
import io

from PIL import Image

from ..adapter import register
from ..schema import ImageInput, StructuredFindings
from ._common import parse_findings_json, resize_long_edge

_MAX_LONG_EDGE = 1024
_NAME = "ct_slice"

_PROMPT_HEAD = (
    "You are a CT OBSERVATION assistant for RESEARCH/EDUCATION ONLY. "
    "You must NOT diagnose, confirm, or rule out any disease. "
    "Describe observable findings only (e.g. opacity, mass, nodule, effusion, "
    "air/fluid level, consolidation, ventricular size, midline shift, bone lesion). "
    'For each finding return a JSON object with keys: name, location, observation, '
    'confidence_note, differential. confidence_note must read '
    '"low/medium/high - UNVALIDATED, not a probability". differential is a list of '
    "possible explanations, never a single diagnosis. Respond with ONLY a JSON array "
    "of these objects (use [] if there are no findings)."
)


class CtSliceAdapter:
    name = _NAME

    def preprocess(self, image_bytes: bytes) -> list[ImageInput]:
        try:
            img = Image.open(io.BytesIO(image_bytes))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"could not open image as an image: {e}") from e
        img = img.convert("L")  # CT is inherently grayscale
        img = resize_long_edge(img, _MAX_LONG_EDGE)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return [ImageInput(b64=b64, label="grayscale")]

    def prompt(self, question: str | None) -> str:
        q = question or "Describe any CT observations visible in this slice."
        return f"{_PROMPT_HEAD}\n\nQuestion: {q}"

    def parse(self, vlm_text: str) -> StructuredFindings:
        return parse_findings_json(vlm_text, _NAME, _NAME)


register(_NAME, CtSliceAdapter())