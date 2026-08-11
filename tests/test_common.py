"""Tests for medical.adapters._common shared helpers."""
import io

from PIL import Image

from medical import safety
from medical.adapters._common import parse_findings_json, resize_long_edge


def _img(w, h, mode="RGB", color=128):
    return Image.new(mode, (w, h), color)


def test_resize_long_edge_noop_when_small():
    img = _img(100, 120)
    out = resize_long_edge(img, 1024)
    assert out.size == (100, 120)


def test_resize_long_edge_downscales_preserving_aspect():
    img = _img(2048, 1024)
    out = resize_long_edge(img, 1024)
    assert max(out.size) <= 1024
    assert out.size == (1024, 512)  # 2:1 aspect preserved


def test_resize_long_edge_never_upscales():
    img = _img(50, 60)
    out = resize_long_edge(img, 1024)
    assert out.size == (50, 60)


def test_parse_findings_json_extracts_findings():
    vlm = '[{"name":"opacity","location":"RLL","observation":"hazy","confidence_note":"low","differential":["effusion"]}]'
    s = parse_findings_json(vlm, "ct_slice", "ct_slice")
    assert s.modality == "ct_slice"
    assert s.adapter == "ct_slice"
    assert s.parse_error is False
    assert len(s.findings) == 1
    assert s.findings[0].name == "opacity"
    assert s.findings[0].location == "RLL"
    assert s.findings[0].differential == ["effusion"]
    assert s.safety_banner == safety.SAFETY_BANNER
    assert s.free_text_report == vlm


def test_parse_findings_json_applies_defaults_on_partial_item():
    vlm = '[{"name":"nodule"}]'
    s = parse_findings_json(vlm, "fundus", "fundus")
    assert s.parse_error is False
    assert s.findings[0].observation == ""
    assert s.findings[0].confidence_note == "low - UNVALIDATED, not a probability"
    assert s.findings[0].differential == []


def test_parse_findings_json_empty_array_is_no_findings_not_error():
    s = parse_findings_json("[]", "ct_slice", "ct_slice")
    assert s.parse_error is False
    assert s.findings == []


def test_parse_findings_json_non_list_json_is_parse_error():
    s = parse_findings_json('{"not":"an array"}', "ct_slice", "ct_slice")
    assert s.parse_error is True
    assert s.findings[0].name == "parse_error"


def test_parse_findings_json_garbage_is_parse_error():
    s = parse_findings_json("totally unstructured prose with no json array", "fundus", "fundus")
    assert s.parse_error is True
    assert s.findings[0].name == "parse_error"
    assert "totally unstructured prose with no json array" in s.free_text_report
    assert s.safety_banner == safety.SAFETY_BANNER


def test_parse_findings_json_empty_response_text():
    s = parse_findings_json("", "ct_slice", "ct_slice")
    assert s.parse_error is True
    assert s.findings[0].observation == "(empty VLM response)"