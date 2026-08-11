"""Structured output models for the medical imaging bridge (pydantic v2).

`safety_banner` defaults to the constant from `safety.py`, so it is
structurally always present — even an error findings object carries it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .safety import SAFETY_BANNER

# Re-export so callers can import the banner from the schema module too.
__all__ = ["ImageInput", "Finding", "StructuredFindings", "SAFETY_BANNER"]

_DEFAULT_CONFIDENCE = "low — UNVALIDATED, not a probability"


class ImageInput(BaseModel):
    """A single VLM-ready image: base64 bytes plus an optional human label.

    Adapters return a list of these (one for a chest X-ray, many for tiles of a
    whole-slide image). `b64` is the raw base64 string Ollama expects.
    """
    b64: str
    label: str = ""


class Finding(BaseModel):
    name: str
    location: str | None = None
    observation: str
    confidence_note: str = Field(default=_DEFAULT_CONFIDENCE)
    differential: list[str] = Field(default_factory=list)


class StructuredFindings(BaseModel):
    modality: str
    adapter: str
    findings: list[Finding] = Field(default_factory=list)
    free_text_report: str = ""
    # Defaulted so it is impossible to construct a findings object without it.
    safety_banner: str = SAFETY_BANNER
    parse_error: bool = False