"""Tests for the analyze_medical_image MCP tool — never-throw contract."""
from unittest import mock

from vision_bridge import config, server


def _patch_resolve(monkeypatch, data=b"\x89PNG\r\n\x1a\n\x00"):
    monkeypatch.setattr(server.image_io, "resolve",
                        mock.MagicMock(return_value=(data, "image/png")))


def _patch_run_adapter(monkeypatch, return_value=None, side_effect=None):
    m = mock.MagicMock(return_value=return_value, side_effect=side_effect)
    # run_adapter is reached as server.medical_orchestrator.run_adapter, so patch
    # it on the submodule the tool actually calls (matches the server.image_io /
    # server.ollama_client patching pattern used by the existing describe_image tests).
    monkeypatch.setattr(server.medical_orchestrator, "run_adapter", m)
    return m


def test_analyze_medical_image_happy_path(monkeypatch):
    from medical.schema import StructuredFindings
    _patch_resolve(monkeypatch)
    fake = StructuredFindings(modality="chest_xray", adapter="chest_xray",
                              findings=[], free_text_report="no findings")
    _patch_run_adapter(monkeypatch, return_value=fake)
    out = server.analyze_medical_image("samples/test.png")
    assert "UNVALIDATED" in out  # banner from the JSON build
    args, kwargs = server.medical_orchestrator.run_adapter.call_args
    assert args[1] == b"\x89PNG\r\n\x1a\n\x00"  # image bytes forwarded


def test_analyze_medical_image_default_modality_is_chest_xray(monkeypatch):
    from medical.schema import StructuredFindings
    _patch_resolve(monkeypatch)
    _patch_run_adapter(monkeypatch, return_value=StructuredFindings(modality="x", adapter="x"))
    server.analyze_medical_image("samples/test.png")
    args, _ = server.medical_orchestrator.run_adapter.call_args
    assert args[0].name == "chest_xray"


def test_analyze_medical_image_image_not_found(monkeypatch):
    monkeypatch.setattr(server.image_io, "resolve",
                        mock.MagicMock(side_effect=FileNotFoundError("image file not found: x.png")))
    run_mock = _patch_run_adapter(monkeypatch)
    out = server.analyze_medical_image("x.png")
    assert out.startswith("Vision bridge error:")
    assert "not found" in out
    run_mock.assert_not_called()


def test_analyze_medical_image_unknown_modality(monkeypatch):
    _patch_resolve(monkeypatch)
    run_mock = _patch_run_adapter(monkeypatch)
    out = server.analyze_medical_image("x.png", modality="nope")
    assert out.startswith("Vision bridge error:")
    assert "nope" in out or "modality" in out.lower()
    run_mock.assert_not_called()


def test_analyze_medical_image_orchestrator_never_propagates(monkeypatch):
    _patch_resolve(monkeypatch)
    # Even if run_adapter raised (it shouldn't), the tool must not.
    _patch_run_adapter(monkeypatch, side_effect=RuntimeError("boom"))
    out = server.analyze_medical_image("x.png")
    assert out.startswith("Vision bridge error:")


def test_analyze_medical_image_too_large(monkeypatch):
    monkeypatch.setattr(server.image_io, "resolve", mock.MagicMock(
        return_value=(b"\x00" * (config.MAX_IMAGE_BYTES + 1), "image/png")))
    run_mock = _patch_run_adapter(monkeypatch)
    out = server.analyze_medical_image("big.png")
    assert out.startswith("Vision bridge error:")
    assert "too large" in out
    run_mock.assert_not_called()


def test_analyze_medical_image_errors_carry_safety_banner(monkeypatch):
    """Every error output from the medical tool carries the UNVALIDATED banner —
    including pre-pipeline failures that never reach the orchestrator."""
    from medical.safety import SAFETY_BANNER

    # Pre-pipeline: image not found.
    monkeypatch.setattr(server.image_io, "resolve", mock.MagicMock(
        side_effect=FileNotFoundError("image file not found: x.png")))
    out = server.analyze_medical_image("x.png")
    assert out.startswith("Vision bridge error:")
    assert SAFETY_BANNER in out

    # Pre-pipeline: unknown modality.
    _patch_resolve(monkeypatch)
    out = server.analyze_medical_image("x.png", modality="nope")
    assert out.startswith("Vision bridge error:")
    assert SAFETY_BANNER in out

    # Post-pipeline: orchestrator raised.
    _patch_run_adapter(monkeypatch, side_effect=RuntimeError("boom"))
    out = server.analyze_medical_image("x.png")
    assert out.startswith("Vision bridge error:")
    assert SAFETY_BANNER in out