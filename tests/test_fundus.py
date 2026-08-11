"""Tests for the fundus adapter — preprocess, prompt, parse, registration."""
import io

from PIL import Image

from medical import adapter as adapter_mod
from medical import safety
from medical.adapters import fundus


def _png_bytes(w=200, h=240, color=(120, 80, 80), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_fundus_is_registered():
    a = adapter_mod.get_adapter("fundus")
    assert a.name == "fundus"


def test_preprocess_returns_single_color_image_resized():
    a = fundus.FundusAdapter()
    out = a.preprocess(_png_bytes(w=2048, h=1024))
    assert len(out) == 1
    img = out[0]
    assert img.b64
    assert img.label == "color"
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(img.b64)))
    assert decoded.mode == "RGB"  # color retained
    assert max(decoded.size) <= 1024


def test_preprocess_converts_grayscale_input_to_rgb():
    a = fundus.FundusAdapter()
    out = a.preprocess(_png_bytes(w=100, h=120, color=128, mode="L"))
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(out[0].b64)))
    assert decoded.mode == "RGB"


def test_preprocess_does_not_upscale_small_image():
    a = fundus.FundusAdapter()
    out = a.preprocess(_png_bytes(w=100, h=120))
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(out[0].b64)))
    assert decoded.size == (100, 120)


def test_preprocess_handles_non_image_bytes():
    a = fundus.FundusAdapter()
    try:
        a.preprocess(b"not an image")
    except Exception as e:
        assert "image" in str(e).lower() or "unidentified" in str(e).lower()
    else:
        assert False, "expected an error for non-image bytes"


def test_prompt_has_safety_no_diagnosis_and_fundus_terms():
    a = fundus.FundusAdapter()
    p = a.prompt(None)
    assert "research/education" in p.lower() or "UNVALIDATED" in p
    assert "not diagnose" in p.lower() or "do not diagnose" in p.lower()
    assert "JSON" in p
    assert "fundus" in p.lower()
    assert "exudates" in p.lower() or "disc" in p.lower()


def test_prompt_uses_custom_question():
    a = fundus.FundusAdapter()
    p = a.prompt("Are there hemorrhages?")
    assert "Are there hemorrhages?" in p


def test_parse_extracts_json_findings():
    a = fundus.FundusAdapter()
    vlm = '[{"name":"hemorrhage","location":"temporal","observation":"flame","confidence_note":"medium","differential":["hypertension"]}]'
    s = a.parse(vlm)
    assert s.modality == "fundus"
    assert s.adapter == "fundus"
    assert s.parse_error is False
    assert s.findings[0].name == "hemorrhage"
    assert s.safety_banner == safety.SAFETY_BANNER


def test_parse_empty_array_means_no_findings_not_error():
    a = fundus.FundusAdapter()
    s = a.parse("[]")
    assert s.parse_error is False
    assert s.findings == []


def test_parse_returns_parse_error_on_garbage():
    a = fundus.FundusAdapter()
    s = a.parse("no json here at all")
    assert s.parse_error is True
    assert s.findings[0].name == "parse_error"