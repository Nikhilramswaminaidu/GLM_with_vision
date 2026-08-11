"""Tests for medical.report — JSON build, free text, and error_findings."""
import json

from medical import report
from medical.schema import Finding, StructuredFindings, SAFETY_BANNER


def _findings(**kw) -> StructuredFindings:
    base = dict(modality="chest_xray", adapter="chest_xray",
                findings=[Finding(name="opacity", observation="hazy")],
                free_text_report="hazy right lower lobe")
    base.update(kw)
    return StructuredFindings(**base)


def test_build_returns_json_string_with_banner():
    out = report.build(_findings())
    data = json.loads(out)
    assert data["safety_banner"] == SAFETY_BANNER
    assert data["findings"][0]["name"] == "opacity"
    assert data["modality"] == "chest_xray"


def test_build_always_has_banner_even_when_omitted():
    s = StructuredFindings(modality="x", adapter="x")
    assert SAFETY_BANNER in report.build(s)


def test_free_text_ends_with_banner():
    out = report.free_text(_findings())
    assert "hazy right lower lobe" in out
    assert out.rstrip().endswith(SAFETY_BANNER)


def test_error_findings_carries_banner_and_parse_error():
    ef = report.error_findings("chest_xray", "vlm_error", "boom")
    assert ef.parse_error is True
    assert ef.safety_banner == SAFETY_BANNER
    assert ef.findings[0].name == "vlm_error"
    assert ef.findings[0].observation == "boom"
    assert ef.adapter == "chest_xray"