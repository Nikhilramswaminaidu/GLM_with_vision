"""Tests for the describe_image MCP tool — the never-throw contract.

FastMCP tools are plain callables, so we call `describe_image` directly with
image_io and llm_client mocked. The contract: every failure path returns a
string starting with "Vision bridge error:" instead of raising. The tool talks
only to the provider-agnostic llm_client dispatcher (no provider plumbing here).
"""

from unittest import mock

from vision_bridge import config, server


def _patch_resolve(monkeypatch, data=b"\x89PNG\r\n\x1a\n\x00", mime="image/png"):
    monkeypatch.setattr(
        server.image_io, "resolve",
        mock.MagicMock(return_value=(data, mime)),
    )


def _patch_describe(monkeypatch, return_value="ok", side_effect=None):
    m = mock.MagicMock()
    if side_effect is not None:
        m.side_effect = side_effect
    else:
        m.return_value = return_value
    monkeypatch.setattr(server.llm_client, "describe", m)
    return m


def test_describe_image_happy_path(monkeypatch):
    _patch_resolve(monkeypatch, b"PNGDATA")
    describe_mock = _patch_describe(monkeypatch, return_value="a red 1x1 square")

    out = server.describe_image("samples/vision_test.png", question="what is it?")

    assert out == "a red 1x1 square"
    args, kwargs = describe_mock.call_args
    assert args[0]  # base64 string non-empty
    assert args[1] == "what is it?"
    # The dispatcher owns provider config — the tool passes only max_tokens/timeout/mime.
    assert "ollama_url" not in kwargs
    assert "base_url" not in kwargs
    assert "model" not in kwargs
    assert "api_key" not in kwargs
    assert kwargs["mime"] == "image/png"


def test_describe_image_threads_mime_from_resolver(monkeypatch):
    _patch_resolve(monkeypatch, b"JPGDATA", mime="image/jpeg")
    describe_mock = _patch_describe(monkeypatch)

    server.describe_image("x.jpg")

    _, kwargs = describe_mock.call_args
    assert kwargs["mime"] == "image/jpeg"


def test_describe_image_uses_default_question(monkeypatch):
    _patch_resolve(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        server.llm_client, "describe",
        lambda b, q, **kw: captured.__setitem__("q", q) or "ok",
    )
    server.describe_image("samples/vision_test.png")
    assert captured["q"] == config.DEFAULT_QUESTION


def test_describe_image_file_not_found(monkeypatch):
    monkeypatch.setattr(
        server.image_io, "resolve",
        mock.MagicMock(side_effect=FileNotFoundError("image file not found: x.png")),
    )
    describe_mock = _patch_describe(monkeypatch)
    out = server.describe_image("x.png")
    assert out.startswith("Vision bridge error:")
    assert "not found" in out
    describe_mock.assert_not_called()


def test_describe_image_value_error(monkeypatch):
    monkeypatch.setattr(
        server.image_io, "resolve",
        mock.MagicMock(side_effect=ValueError("empty image source")),
    )
    out = server.describe_image("")
    assert out.startswith("Vision bridge error:")
    assert "empty" in out


def test_describe_image_connection_error(monkeypatch):
    monkeypatch.setattr(
        server.image_io, "resolve",
        mock.MagicMock(side_effect=ConnectionError("could not download")),
    )
    out = server.describe_image("https://example.com/x.png")
    assert out.startswith("Vision bridge error:")


def test_describe_image_llm_unreachable(monkeypatch):
    _patch_resolve(monkeypatch)
    _patch_describe(monkeypatch, side_effect=ConnectionError("Ollama not reachable"))
    out = server.describe_image("samples/vision_test.png")
    assert out.startswith("Vision bridge error:")
    assert "Ollama" in out


def test_describe_image_model_not_found(monkeypatch):
    _patch_resolve(monkeypatch)
    _patch_describe(monkeypatch, side_effect=FileNotFoundError("model 'qwen3.5:397b' not found"))
    out = server.describe_image("samples/vision_test.png")
    assert out.startswith("Vision bridge error:")
    assert "model" in out


def test_describe_image_unexpected_exception_still_returns_string(monkeypatch):
    _patch_resolve(monkeypatch)
    _patch_describe(monkeypatch, side_effect=RuntimeError("kaboom"))
    out = server.describe_image("samples/vision_test.png")
    assert out.startswith("Vision bridge error:")
    assert "RuntimeError" in out


def test_describe_image_too_large(monkeypatch):
    monkeypatch.setattr(
        server.image_io, "resolve",
        mock.MagicMock(return_value=(b"\x00" * (config.MAX_IMAGE_BYTES + 1), "image/png")),
    )
    describe_mock = _patch_describe(monkeypatch)
    out = server.describe_image("big.png")
    assert out.startswith("Vision bridge error:")
    assert "too large" in out
    describe_mock.assert_not_called()