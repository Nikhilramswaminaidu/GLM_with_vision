"""Tests for the describe_clipboard_image MCP tool — the never-throw contract.

FastMCP tools are plain callables, so we call `describe_clipboard_image` directly
with PIL.ImageGrab and ollama_client mocked. The contract: every failure path
returns a string starting with "Vision bridge error:" instead of raising.
"""

from unittest import mock

from PIL import Image

from vision_bridge import config, server


def _patch_clipboard(monkeypatch, returns):
    monkeypatch.setattr(server.ImageGrab, "grabclipboard", mock.MagicMock(return_value=returns))


def _patch_describe(monkeypatch, returns):
    monkeypatch.setattr(server.ollama_client, "describe", mock.MagicMock(return_value=returns))


def test_happy_path(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (8, 8)))
    _patch_describe(monkeypatch, "a red square")
    out = server.describe_clipboard_image(question="what is it?")
    assert out == "a red square"
    args, kwargs = server.ollama_client.describe.call_args
    assert args[0]  # base64 non-empty
    assert args[1] == "what is it?"
    assert kwargs["ollama_url"] == config.OLLAMA_URL
    assert kwargs["model"] == config.VISION_MODEL


def test_uses_default_question(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (4, 4)))
    captured = {}
    monkeypatch.setattr(
        server.ollama_client, "describe",
        lambda b, q, **kw: captured.__setitem__("q", q) or "ok",
    )
    server.describe_clipboard_image()
    assert captured["q"] == config.DEFAULT_QUESTION


def test_no_image_on_clipboard(monkeypatch):
    _patch_clipboard(monkeypatch, None)
    describe_mock = mock.MagicMock()
    monkeypatch.setattr(server.ollama_client, "describe", describe_mock)
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "no image" in out
    describe_mock.assert_not_called()


def test_non_image_clipboard(monkeypatch):
    # grabclipboard() returns a list of file paths when files are copied
    _patch_clipboard(monkeypatch, ["C:/some/file.png"])
    describe_mock = mock.MagicMock()
    monkeypatch.setattr(server.ollama_client, "describe", describe_mock)
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "no image" in out
    describe_mock.assert_not_called()


def test_grabclipboard_raises(monkeypatch):
    monkeypatch.setattr(
        server.ImageGrab, "grabclipboard",
        mock.MagicMock(side_effect=OSError("no display")),
    )
    describe_mock = mock.MagicMock()
    monkeypatch.setattr(server.ollama_client, "describe", describe_mock)
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "could not read clipboard" in out
    assert "OSError" in out
    describe_mock.assert_not_called()


def test_ollama_unreachable(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (8, 8)))
    monkeypatch.setattr(
        server.ollama_client, "describe",
        mock.MagicMock(side_effect=ConnectionError("Ollama not reachable")),
    )
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "Ollama" in out


def test_model_not_found(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (8, 8)))
    monkeypatch.setattr(
        server.ollama_client, "describe",
        mock.MagicMock(side_effect=FileNotFoundError("model 'qwen3.5:397b' not found")),
    )
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "model" in out


def test_unexpected_exception_still_returns_string(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (8, 8)))
    monkeypatch.setattr(
        server.ollama_client, "describe",
        mock.MagicMock(side_effect=RuntimeError("kaboom")),
    )
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "RuntimeError" in out


def test_too_large(monkeypatch):
    _patch_clipboard(monkeypatch, Image.new("RGB", (8, 8)))
    # Force the small PNG to exceed the cap.
    monkeypatch.setattr(server.config, "MAX_IMAGE_BYTES", 10)
    describe_mock = mock.MagicMock()
    monkeypatch.setattr(server.ollama_client, "describe", describe_mock)
    out = server.describe_clipboard_image()
    assert out.startswith("Vision bridge error:")
    assert "too large" in out
    describe_mock.assert_not_called()