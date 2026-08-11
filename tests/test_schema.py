"""Tests for medical.schema — pydantic models and the always-present banner."""
import pytest
from pydantic import ValidationError

from medical import schema


def test_image_input_defaults():
    img = schema.ImageInput(b64="AAAA")
    assert img.b64 == "AAAA"
    assert img.label == ""


def test_finding_requires_name_and_observation():
    f = schema.Finding(name="opacity", observation="hazy right lower lobe")
    assert f.location is None
    assert f.differential == []
    assert "UNVALIDATED" in f.confidence_note


def test_finding_accepts_optional_fields():
    f = schema.Finding(
        name="opacity",
        location="right lower lobe",
        observation="hazy",
        confidence_note="low - guess",
        differential=["effusion", "consolidation"],
    )
    assert f.location == "right lower lobe"
    assert f.differential == ["effusion", "consolidation"]


def test_structured_findings_banner_is_default_and_constant():
    s = schema.StructuredFindings(modality="chest_xray", adapter="chest_xray")
    assert s.safety_banner == schema.SAFETY_BANNER
    assert s.findings == []
    assert s.free_text_report == ""
    assert s.parse_error is False


def test_structured_findings_round_trips_json():
    s = schema.StructuredFindings(
        modality="chest_xray",
        adapter="chest_xray",
        findings=[schema.Finding(name="cardiomegaly", observation="enlarged cardiac silhouette")],
        free_text_report="enlarged heart",
    )
    js = s.model_dump_json()
    assert "UNVALIDATED" in js
    again = schema.StructuredFindings.model_validate_json(js)
    assert again.findings[0].name == "cardiomegaly"
    assert again.safety_banner == schema.SAFETY_BANNER


def test_structured_findings_requires_modality():
    with pytest.raises(ValidationError):
        schema.StructuredFindings(adapter="chest_xray")


def test_structured_findings_requires_adapter():
    with pytest.raises(ValidationError):
        schema.StructuredFindings(modality="chest_xray")


def test_finding_requires_observation():
    with pytest.raises(ValidationError):
        schema.Finding(name="opacity")  # observation is required


def test_finding_default_confidence_note_uses_em_dash():
    # The default confidence note separates with an em-dash (—), not a hyphen,
    # so it renders as "low — UNVALIDATED, not a probability".
    f = schema.Finding(name="opacity", observation="hazy")
    assert "—" in f.confidence_note
    assert "low" in f.confidence_note
    assert "UNVALIDATED" in f.confidence_note