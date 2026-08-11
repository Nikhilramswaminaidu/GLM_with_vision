"""Tests for the ct_slice adapter — preprocess, prompt, parse, registration."""
import io

from PIL import Image

from medical import adapter as adapter_mod
from medical import safety
from medical.adapters import ct_slice


def _png_bytes(w=200, h=240, color=128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (color, color, color)).save(buf, format="PNG")
    return buf.getvalue()


def test_ct_slice_is_registered():
    a = adapter_mod.get_adapter("ct_slice")
    assert a.name == "ct_slice"


def test_preprocess_returns_single_grayscale_image_resized():
    a = ct_slice.CtSliceAdapter()
    out = a.preprocess(_png_bytes(w=2048, h=2048))
    assert len(out) == 1
    img = out[0]
    assert img.b64
    assert img.label == "grayscale"
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(img.b64)))
    assert decoded.mode == "L"
    assert max(decoded.size) <= 1024


def test_preprocess_does_not_upscale_small_image():
    a = ct_slice.CtSliceAdapter()
    out = a.preprocess(_png_bytes(w=100, h=120))
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(out[0].b64)))
    assert decoded.size == (100, 120)


def test_preprocess_handles_non_image_bytes():
    a = ct_slice.CtSliceAdapter()
    try:
        a.preprocess(b"not an image")
    except Exception as e:
        assert "image" in str(e).lower() or "unidentified" in str(e).lower()
    else:
        assert False, "expected an error for non-image bytes"


def test_prompt_has_safety_no_diagnosis_and_ct_terms():
    a = ct_slice.CtSliceAdapter()
    p = a.prompt(None)
    assert "research/education" in p.lower() or "UNVALIDATED" in p
    assert "not diagnose" in p.lower() or "do not diagnose" in p.lower()
    assert "JSON" in p
    assert "CT" in p
    assert "midline shift" in p.lower() or "nodule" in p.lower()


def test_prompt_uses_custom_question():
    a = ct_slice.CtSliceAdapter()
    p = a.prompt("Is there an acute finding?")
    assert "Is there an acute finding?" in p
    assert _prompt_head_present(a)


def _prompt_head_present(a):
    return "JSON" in a.prompt(None)


def test_parse_extracts_json_findings():
    a = ct_slice.CtSliceAdapter()
    vlm = '[{"name":"opacity","location":"right lower lobe","observation":"hazy","confidence_note":"low","differential":["effusion"]}]'
    s = a.parse(vlm)
    assert s.modality == "ct_slice"
    assert s.adapter == "ct_slice"
    assert s.parse_error is False
    assert s.findings[0].name == "opacity"
    assert s.safety_banner == safety.SAFETY_BANNER


def test_parse_empty_array_means_no_findings_not_error():
    a = ct_slice.CtSliceAdapter()
    s = a.parse("[]")
    assert s.parse_error is False
    assert s.findings == []


def test_parse_returns_parse_error_on_garbage():
    a = ct_slice.CtSliceAdapter()
    s = a.parse("totally unstructured prose with no json array anywhere")
    assert s.parse_error is True
    assert s.findings[0].name == "parse_error"