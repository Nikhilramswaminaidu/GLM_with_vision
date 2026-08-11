"""Tests for the chest_xray adapter — preprocess, prompt, parse, registration."""
import io, json

from PIL import Image

from medical import adapter as adapter_mod
from medical import safety
from medical.adapters import chest_xray


def _png_bytes(w=200, h=240, color=128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (color, color, color)).save(buf, format="PNG")
    return buf.getvalue()


def test_chest_xray_is_registered():
    a = adapter_mod.get_adapter("chest_xray")
    assert a.name == "chest_xray"


def test_preprocess_returns_single_grayscale_image_resized():
    a = chest_xray.ChestXrayAdapter()
    out = a.preprocess(_png_bytes(w=2048, h=2048))
    assert len(out) == 1
    img = out[0]
    assert img.b64  # non-empty base64
    # decoded image is grayscale and long edge <= 1024
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(img.b64)))
    assert decoded.mode == "L"
    assert max(decoded.size) <= 1024


def test_preprocess_does_not_upscale_small_image():
    a = chest_xray.ChestXrayAdapter()
    out = a.preprocess(_png_bytes(w=100, h=120))
    decoded = Image.open(io.BytesIO(__import__("base64").b64decode(out[0].b64)))
    assert decoded.size == (100, 120)


def test_preprocess_handles_non_image_bytes():
    a = chest_xray.ChestXrayAdapter()
    try:
        a.preprocess(b"not an image")
    except Exception as e:
        # must raise a recognizable error (orchestrator catches it)
        assert "image" in str(e).lower() or "unidentified" in str(e).lower()
    else:
        assert False, "expected an error for non-image bytes"


def test_prompt_has_safety_and_no_diagnosis():
    a = chest_xray.ChestXrayAdapter()
    p = a.prompt(None)
    assert "research/education" in p.lower() or "UNVALIDATED" in p
    assert "not diagnose" in p.lower() or "do not diagnose" in p.lower()
    assert "JSON" in p


def test_parse_extracts_json_findings():
    a = chest_xray.ChestXrayAdapter()
    vlm = 'Here are the findings:\n[{"name":"opacity","location":"right lower lobe","observation":"hazy","confidence_note":"low","differential":["effusion"]}]'
    s = a.parse(vlm)
    assert s.modality == "chest_xray"
    assert s.adapter == "chest_xray"
    assert s.parse_error is False
    assert s.findings[0].name == "opacity"
    assert s.findings[0].location == "right lower lobe"
    assert s.safety_banner == safety.SAFETY_BANNER


def test_parse_returns_parse_error_on_garbage():
    a = chest_xray.ChestXrayAdapter()
    s = a.parse("totally unstructured prose with no json array anywhere")
    assert s.parse_error is True
    assert s.findings[0].name == "parse_error"
    assert "totally unstructured" in s.free_text_report


def test_parse_empty_array_means_no_findings_not_error():
    a = chest_xray.ChestXrayAdapter()
    s = a.parse("[]")
    assert s.parse_error is False
    assert s.findings == []


def test_import_medical_registers_chest_xray():
    """A fresh `import medical` (no direct chest_xray import) must register the adapter.

    Runs in a subprocess so the module-level `from medical.adapters import chest_xray`
    in this test file does not pre-register the adapter. Proves the package-import
    chain: import medical -> medical.__init__ imports adapters -> adapters.__init__
    imports chest_xray -> register("chest_xray", ...) fires.
    """
    import os, subprocess, sys
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result = subprocess.run(
        [sys.executable, "-c",
         "import medical; from medical import adapter; "
         "print(adapter.get_adapter('chest_xray').name)"],
        capture_output=True, text=True, cwd=repo_root,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert result.stdout.strip() == "chest_xray"


def test_parse_delegates_to_common_helper():
    """chest_xray.parse must agree with parse_findings_json (guards the refactor)."""
    from medical.adapters._common import parse_findings_json
    a = chest_xray.ChestXrayAdapter()
    vlm = '[{"name":"opacity","location":"RLL","observation":"hazy","confidence_note":"low","differential":["effusion"]}]'
    direct = a.parse(vlm)
    helper = parse_findings_json(vlm, "chest_xray", "chest_xray")
    assert direct.model_dump() == helper.model_dump()