"""Tests for medical.orchestrator — the shared flow, never raises."""
from unittest import mock

from medical import orchestrator
from medical.schema import ImageInput, StructuredFindings


class _FakeAdapter:
    name = "fake"
    preprocess = mock.MagicMock(return_value=[ImageInput(b64="AAAA")])
    prompt = mock.MagicMock(return_value="PROMPT")
    parse = mock.MagicMock(return_value=StructuredFindings(modality="fake", adapter="fake"))


def test_run_adapter_happy_path(monkeypatch):
    monkeypatch.setattr(orchestrator.ollama_client, "describe_images",
                        mock.MagicMock(return_value="VLM TEXT"))
    a = _FakeAdapter()
    out = orchestrator.run_adapter(
        a, b"img", "describe it",
        ollama_url="http://localhost:11434", model="m",
    )
    a.preprocess.assert_called_once_with(b"img")
    # prompt was called with the (possibly rewritten) question
    a.prompt.assert_called_once()
    orchestrator.ollama_client.describe_images.assert_called_once()
    args, kwargs = orchestrator.ollama_client.describe_images.call_args
    assert args[0] == ["AAAA"]
    assert args[1] == "PROMPT"
    a.parse.assert_called_once_with("VLM TEXT")
    assert out.modality == "fake"
    assert out.safety_banner  # banner always present


def test_run_adapter_preprocess_error_never_raises(monkeypatch):
    a = _FakeAdapter()
    a.preprocess = mock.MagicMock(side_effect=ValueError("bad bytes"))
    out = orchestrator.run_adapter(a, b"x", None, ollama_url="u", model="m")
    assert out.parse_error is True
    assert out.findings[0].name == "preprocess_error"
    assert "bad bytes" in out.findings[0].observation


def test_run_adapter_vlm_error_never_raises(monkeypatch):
    monkeypatch.setattr(orchestrator.ollama_client, "describe_images",
                        mock.MagicMock(side_effect=ConnectionError("nope")))
    out = orchestrator.run_adapter(_FakeAdapter(), b"x", None, ollama_url="u", model="m")
    assert out.parse_error is True
    assert out.findings[0].name == "vlm_error"
    assert "nope" in out.findings[0].observation


def test_run_adapter_parse_error_never_raises(monkeypatch):
    monkeypatch.setattr(orchestrator.ollama_client, "describe_images",
                        mock.MagicMock(return_value="RAW"))
    a = _FakeAdapter()
    a.parse = mock.MagicMock(side_effect=RuntimeError("parse bug"))
    out = orchestrator.run_adapter(a, b"x", None, ollama_url="u", model="m")
    assert out.parse_error is True
    assert out.findings[0].name == "parse_error"
    assert "parse bug" in out.findings[0].observation
    assert out.free_text_report == "RAW"


def test_run_adapter_rewrites_diagnosis_question(monkeypatch):
    captured = {}

    def fake_describe(images, question, **kw):
        captured["q"] = question
        return "ok"

    monkeypatch.setattr(orchestrator.ollama_client, "describe_images", fake_describe)
    a = _FakeAdapter()
    a.prompt = lambda q: q  # echo the (rewritten) question
    orchestrator.run_adapter(a, b"x", "Does this patient have TB?", ollama_url="u", model="m")
    assert "observ" in captured["q"].lower() or "finding" in captured["q"].lower()


def test_run_adapter_prompt_error_never_raises(monkeypatch):
    # adapter.prompt raising must become an error finding, not propagate.
    describe = mock.MagicMock()
    monkeypatch.setattr(orchestrator.ollama_client, "describe_images", describe)
    a = _FakeAdapter()
    a.prompt = mock.MagicMock(side_effect=ValueError("bad prompt"))
    out = orchestrator.run_adapter(a, b"x", None, ollama_url="u", model="m")
    assert out.parse_error is True
    assert out.findings[0].name == "prompt_error"
    assert "bad prompt" in out.findings[0].observation
    assert out.safety_banner  # banner present even on a stage failure
    describe.assert_not_called()  # never reached the VLM


def test_run_adapter_empty_images_never_raises(monkeypatch):
    # adapter.preprocess returning [] must become an error finding, not propagate.
    describe = mock.MagicMock()
    monkeypatch.setattr(orchestrator.ollama_client, "describe_images", describe)
    a = _FakeAdapter()
    a.preprocess = mock.MagicMock(return_value=[])
    out = orchestrator.run_adapter(a, b"x", None, ollama_url="u", model="m")
    assert out.parse_error is True
    assert out.findings[0].name == "preprocess_error"
    assert "no images" in out.findings[0].observation.lower()
    assert out.safety_banner
    describe.assert_not_called()  # never reached the VLM