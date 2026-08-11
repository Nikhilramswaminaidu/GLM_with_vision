"""Tests for image_io.resolve — file / base64 / URL resolution + error paths."""

import base64
import binascii
from unittest import mock

import pytest

from vision_bridge import image_io

# A 1x1 red PNG (valid, minimal).
RED_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="
RED_PNG_BYTES = base64.b64decode(RED_PNG_B64)


def test_resolve_file_path(tmp_path):
    p = tmp_path / "img.png"
    p.write_bytes(RED_PNG_BYTES)
    data, mime = image_io.resolve(str(p))
    assert data == RED_PNG_BYTES
    assert mime == "image/png"


def test_resolve_file_path_detects_jpeg(tmp_path):
    jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 10
    p = tmp_path / "x.jpg"
    p.write_bytes(jpeg)
    _data, mime = image_io.resolve(str(p))
    assert mime == "image/jpeg"


def test_resolve_data_uri():
    src = f"data:image/png;base64,{RED_PNG_B64}"
    data, mime = image_io.resolve(src)
    assert data == RED_PNG_BYTES
    assert mime == "image/png"


def test_resolve_raw_base64():
    data, mime = image_io.resolve(RED_PNG_B64)
    assert data == RED_PNG_BYTES
    assert mime == "image/png"


def test_resolve_missing_path_reports_not_found():
    with pytest.raises(FileNotFoundError):
        image_io.resolve("does/not/exist.png")


def test_resolve_nonexistent_non_base64_path_reports_not_found():
    # A plain missing path that isn't valid base64 should still be a
    # FileNotFoundError (the most useful diagnosis), not a base64 error.
    with pytest.raises(FileNotFoundError):
        image_io.resolve("mockups/login.png")


def test_resolve_empty_source():
    with pytest.raises(ValueError):
        image_io.resolve("   ")


def test_resolve_empty_file(tmp_path):
    p = tmp_path / "empty.png"
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        image_io.resolve(str(p))


def _fake_response(content, status=200, content_type="image/png"):
    resp = mock.MagicMock()
    resp.status_code = status
    resp.headers = {"Content-Type": content_type}
    resp.raise_for_status = mock.MagicMock(
        side_effect=None if status < 400 else Exception("http error")
    )

    def iter_content(chunk_size=8192):
        for i in range(0, len(content), chunk_size):
            yield content[i : i + chunk_size]

    resp.iter_content = iter_content
    resp.close = mock.MagicMock()
    return resp


def test_resolve_url(monkeypatch):
    captured = {}

    def fake_get(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return _fake_response(RED_PNG_BYTES)

    monkeypatch.setattr(image_io.requests, "get", fake_get)
    data, mime = image_io.resolve("https://example.com/a.png")
    assert data == RED_PNG_BYTES
    assert mime == "image/png"
    assert captured["url"] == "https://example.com/a.png"


def test_resolve_url_uses_declared_mime(monkeypatch):
    monkeypatch.setattr(
        image_io.requests, "get", lambda *a, **k: _fake_response(RED_PNG_BYTES, content_type="image/jpeg")
    )
    _data, mime = image_io.resolve("https://example.com/a.jpg")
    assert mime == "image/jpeg"


def test_resolve_url_download_failure(monkeypatch):
    import requests

    def fake_get(url, **kwargs):
        raise requests.ConnectionError("boom")

    monkeypatch.setattr(image_io.requests, "get", fake_get)
    with pytest.raises(ConnectionError):
        image_io.resolve("https://example.com/a.png")


def test_resolve_url_size_cap(monkeypatch):
    big = b"\x00" * (1024)
    monkeypatch.setattr(image_io.requests, "get", lambda *a, **k: _fake_response(big))
    with pytest.raises(ValueError):
        image_io.resolve("https://example.com/big.png", max_bytes=512)


def test_resolve_url_empty_body(monkeypatch):
    monkeypatch.setattr(image_io.requests, "get", lambda *a, **k: _fake_response(b""))
    with pytest.raises(ValueError):
        image_io.resolve("https://example.com/empty.png")