"""Tests for ollama_client.describe — payload shape, parsing, error paths."""

from unittest import mock

import pytest

from vision_bridge import ollama_client


def _resp(status, body=None, *, json_body=None, raise_for=None):
    r = mock.MagicMock()
    r.status_code = status
    r.text = "" if body is None else body
    if json_body is not None:
        r.json = mock.MagicMock(return_value=json_body)
    else:
        r.json = mock.MagicMock(side_effect=ValueError("no json"))
    return r


def test_describe_sends_correct_payload(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _resp(200, json_body={"message": {"role": "assistant", "content": "a red square"}})

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)

    out = ollama_client.describe(
        "BASE64", "what is this?",
        ollama_url="http://localhost:11434",
        model="qwen3.5:397b",
    )

    assert out == "a red square"
    assert captured["url"] == "http://localhost:11434/api/chat"
    p = captured["payload"]
    assert p["model"] == "qwen3.5:397b"
    assert p["stream"] is False
    assert p["messages"][0]["content"] == "what is this?"
    assert p["messages"][0]["images"] == ["BASE64"]
    assert p["options"]["num_predict"] == 1024
    assert captured["timeout"] == 120.0
    # No key -> no Authorization header (local Ollama needs none).
    assert "Authorization" not in (captured["headers"] or {})


def test_describe_sends_bearer_auth(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (
            captured.update(headers),
            _resp(200, json_body={"message": {"content": "x"}}),
        )[1],
    )
    ollama_client.describe(
        "B", "q", ollama_url="https://ollama.com", model="m", api_key="sk-test-123",
    )
    assert captured["Authorization"] == "Bearer sk-test-123"


def test_describe_cloud_url_used(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (captured.__setitem__("url", url), _resp(200, json_body={"message": {"content": "x"}}))[1],
    )
    ollama_client.describe("B", "q", ollama_url="https://ollama.com", model="m", api_key="k")
    assert captured["url"] == "https://ollama.com/api/chat"


def test_describe_401(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(401, body="unauthorized", json_body={"error": "bad key"}),
    )
    with pytest.raises(ConnectionError) as exc:
        ollama_client.describe("B", "q", ollama_url="https://ollama.com", model="m", api_key="bad")
    assert "credentials" in str(exc.value).lower()


def test_describe_403(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(403, body="forbidden", json_body={"error": "forbidden"}),
    )
    with pytest.raises(ConnectionError):
        ollama_client.describe("B", "q", ollama_url="https://ollama.com", model="m", api_key="bad")


def test_describe_strips_trailing_slash(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (captured.__setitem__("url", url), _resp(200, json_body={"message": {"content": "x"}}))[1],
    )
    ollama_client.describe("B", "q", ollama_url="http://localhost:11434/", model="m")
    assert captured["url"] == "http://localhost:11434/api/chat"


def test_describe_connection_error(monkeypatch):
    import requests

    def fake_post(url, json=None, headers=None, timeout=None):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    with pytest.raises(ConnectionError):
        ollama_client.describe("B", "q", ollama_url="http://localhost:11434", model="m")


def test_describe_model_not_found(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(404, body="model not found", json_body={"error": "model not found"}),
    )
    with pytest.raises(FileNotFoundError) as exc:
        ollama_client.describe("B", "q", ollama_url="https://ollama.com", model="qwen3.5:397b")
    assert "not available" in str(exc.value)
    assert "qwen3.5:397b" in str(exc.value)


def test_describe_http_500(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(500, body="server error"),
    )
    with pytest.raises(RuntimeError) as exc:
        ollama_client.describe("B", "q", ollama_url="http://localhost:11434", model="m")
    assert "500" in str(exc.value)


def test_describe_non_json_response(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(200, body="not json"),
    )
    with pytest.raises(RuntimeError):
        ollama_client.describe("B", "q", ollama_url="http://localhost:11434", model="m")


def test_describe_empty_content_returns_empty(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={"message": {"content": ""}}),
    )
    assert ollama_client.describe("B", "q", ollama_url="http://localhost:11434", model="m") == ""


def test_describe_missing_message_key(monkeypatch):
    monkeypatch.setattr(
        ollama_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={"done": True}),
    )
    assert ollama_client.describe("B", "q", ollama_url="http://localhost:11434", model="m") == ""


def test_describe_images_sends_all_images(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["payload"] = json
        return _resp(200, json_body={"message": {"content": "ok"}})

    monkeypatch.setattr(ollama_client.requests, "post", fake_post)
    out = ollama_client.describe_images(
        ["AAA", "BBB"], "describe both tiles",
        ollama_url="http://localhost:11434", model="qwen3.5:397b",
    )
    assert out == "ok"
    p = captured["payload"]
    assert p["messages"][0]["images"] == ["AAA", "BBB"]
    assert p["messages"][0]["content"] == "describe both tiles"
    assert p["options"]["num_predict"] == 1024


def test_describe_images_empty_list_raises(monkeypatch):
    monkeypatch.setattr(ollama_client.requests, "post",
                        lambda *a, **k: _resp(200, json_body={"message": {"content": "x"}}))
    with pytest.raises(ValueError):
        ollama_client.describe_images([], "q", ollama_url="http://localhost:11434", model="m")