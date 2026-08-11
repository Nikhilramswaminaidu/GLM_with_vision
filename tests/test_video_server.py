"""Tests for the describe_video MCP tool — the never-throw contract.

FastMCP tools are plain callables, so we call `describe_video` directly with
`tools.sample_video.extract_frames_bytes` and `ollama_client.describe_images`
mocked. The contract mirrors `describe_image`: every failure path returns a
string starting with "Vision bridge error:" instead of raising.

v1 supports local file paths only; `extract_frames_bytes` owns opening the file
(there is no separate existence pre-check in the tool), so the happy path does
not require a real file on disk.
"""

from unittest import mock

from vision_bridge import config, server


def _patch_frames(monkeypatch, frames=(b"\x89PNG\r\n\x1a\n\x00",) * 3):
    """Make extract_frames_bytes return synthetic PNG bytes without cv2."""
    monkeypatch.setattr(
        server.sample_video, "extract_frames_bytes",
        mock.MagicMock(return_value=list(frames)),
    )


def test_describe_video_happy_path(monkeypatch):
    _patch_frames(monkeypatch, frames=(b"PNG1", b"PNG2"))
    monkeypatch.setattr(
        server.ollama_client, "describe_images",
        mock.MagicMock(return_value="the user logs in, a dashboard appears"),
    )

    out = server.describe_video("clip.mp4", question="describe the flow", n_frames=2)

    assert out == "the user logs in, a dashboard appears"
    # frames forwarded as base64 strings, in order
    fb_args, fb_kwargs = server.sample_video.extract_frames_bytes.call_args
    assert fb_args == ("clip.mp4", 2)
    img_args, img_kwargs = server.ollama_client.describe_images.call_args
    images = img_args[0]
    assert len(images) == 2
    assert all(isinstance(s, str) and s for s in images)
    assert img_args[1] == "describe the flow"
    assert img_kwargs["ollama_url"] == config.OLLAMA_URL
    assert img_kwargs["model"] == config.VISION_MODEL
    assert img_kwargs["max_tokens"] == config.DEFAULT_MAX_TOKENS


def test_describe_video_uses_default_question(monkeypatch):
    _patch_frames(monkeypatch)
    captured = {}
    monkeypatch.setattr(
        server.ollama_client, "describe_images",
        lambda imgs, q, **kw: captured.__setitem__("q", q) or "ok",
    )
    server.describe_video("clip.mp4")
    assert captured["q"] == config.DEFAULT_VIDEO_QUESTION


def test_describe_video_frame_extraction_fails(monkeypatch):
    monkeypatch.setattr(
        server.sample_video, "extract_frames_bytes",
        mock.MagicMock(side_effect=RuntimeError("could not open video: clip.mp4")),
    )
    describe_mock = mock.MagicMock()
    monkeypatch.setattr(server.ollama_client, "describe_images", describe_mock)

    out = server.describe_video("clip.mp4")

    assert out.startswith("Vision bridge error:")
    assert "could not open video" in out
    describe_mock.assert_not_called()


def test_describe_video_ollama_unreachable(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(
        server.ollama_client, "describe_images",
        mock.MagicMock(side_effect=ConnectionError("Ollama not reachable")),
    )
    out = server.describe_video("clip.mp4")
    assert out.startswith("Vision bridge error:")
    assert "Ollama" in out


def test_describe_video_model_not_found(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(
        server.ollama_client, "describe_images",
        mock.MagicMock(side_effect=FileNotFoundError("model 'qwen3.5:397b' not found")),
    )
    out = server.describe_video("clip.mp4")
    assert out.startswith("Vision bridge error:")
    assert "model" in out


def test_describe_video_unexpected_exception_still_returns_string(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(
        server.ollama_client, "describe_images",
        mock.MagicMock(side_effect=RuntimeError("kaboom")),
    )
    out = server.describe_video("clip.mp4")
    assert out.startswith("Vision bridge error:")
    assert "RuntimeError" in out


def test_describe_video_clamps_n_frames_to_minimum(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(server.ollama_client, "describe_images",
                        mock.MagicMock(return_value="ok"))
    server.describe_video("clip.mp4", n_frames=0)
    args, _ = server.sample_video.extract_frames_bytes.call_args
    assert args[1] == 1  # clamped up to 1


def test_describe_video_clamps_n_frames_to_cap(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(server.ollama_client, "describe_images",
                        mock.MagicMock(return_value="ok"))
    server.describe_video("clip.mp4", n_frames=999)
    args, _ = server.sample_video.extract_frames_bytes.call_args
    assert args[1] == config.VIDEO_MAX_FRAMES


def test_describe_video_empty_result_returns_empty_string(monkeypatch):
    _patch_frames(monkeypatch)
    monkeypatch.setattr(server.ollama_client, "describe_images",
                        mock.MagicMock(return_value=""))
    out = server.describe_video("clip.mp4")
    assert out == ""