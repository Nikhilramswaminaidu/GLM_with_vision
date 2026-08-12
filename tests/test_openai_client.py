"""Tests for openai_client.describe — OpenAI-compatible Chat Completions vision
format: payload shape (image_url data URI), Bearer auth, choices parsing,
and the same typed-exception contract as ollama_client (ConnectionError /
FileNotFoundError / RuntimeError), never a bare raise out of a tool."""

from unittest import mock

import pytest

from vision_bridge import openai_client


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
        return _resp(200, json_body={"choices": [{"message": {"content": "a red square"}}]})

    monkeypatch.setattr(openai_client.requests, "post", fake_post)

    out = openai_client.describe(
        "BASE64", "what is this?",
        base_url="https://api.openai.com/v1",
        model="gpt-4o",
        api_key="sk-test",
    )

    assert out == "a red square"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    p = captured["payload"]
    assert p["model"] == "gpt-4o"
    assert p["max_tokens"] == 1024
    content = p["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "what is this?"}
    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,BASE64"},
    }
    assert captured["timeout"] == 120.0
    assert captured["headers"]["Authorization"] == "Bearer sk-test"


def test_describe_uses_mime_in_data_uri(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (
            captured.__setitem__("payload", json),
            _resp(200, json_body={"choices": [{"message": {"content": "x"}}]}),
        )[1],
    )
    openai_client.describe(
        "B", "q", base_url="https://api.openai.com/v1", model="m",
        api_key="k", mime="image/jpeg",
    )
    assert captured["payload"]["messages"][0]["content"][1]["image_url"]["url"] == (
        "data:image/jpeg;base64,B"
    )


def test_describe_no_key_omits_authorization(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (
            captured.__setitem__("headers", headers),
            _resp(200, json_body={"choices": [{"message": {"content": "x"}}]}),
        )[1],
    )
    # A local OpenAI-compatible server may need no key.
    openai_client.describe("B", "q", base_url="http://localhost:8000/v1", model="m")
    assert "Authorization" not in (captured["headers"] or {})


def test_describe_strips_trailing_slash(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda url, json=None, headers=None, timeout=None: (
            captured.__setitem__("url", url),
            _resp(200, json_body={"choices": [{"message": {"content": "x"}}]}),
        )[1],
    )
    openai_client.describe("B", "q", base_url="https://api.openai.com/v1/", model="m", api_key="k")
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"


def test_describe_401(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(401, body="unauthorized", json_body={"error": {"message": "bad key"}}),
    )
    with pytest.raises(ConnectionError) as exc:
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m", api_key="bad")
    assert "credentials" in str(exc.value).lower()


def test_describe_403(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(403, body="forbidden"),
    )
    with pytest.raises(ConnectionError):
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m", api_key="bad")


def test_describe_connection_error(monkeypatch):
    import requests

    def fake_post(url, json=None, headers=None, timeout=None):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(openai_client.requests, "post", fake_post)
    with pytest.raises(ConnectionError):
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m")


def test_describe_model_not_found(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(404, body="model not found", json_body={"error": {"message": "model not found"}}),
    )
    with pytest.raises(FileNotFoundError) as exc:
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="gpt-4o")
    assert "not available" in str(exc.value)
    assert "gpt-4o" in str(exc.value)


def test_describe_http_500(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(500, body="server error"),
    )
    with pytest.raises(RuntimeError) as exc:
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m")
    assert "500" in str(exc.value)


def test_describe_non_json_response(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, body="not json"),
    )
    with pytest.raises(RuntimeError):
        openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m")


def test_describe_empty_content_returns_empty(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={"choices": [{"message": {"content": ""}}]}),
    )
    assert openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m", api_key="k") == ""


def test_describe_falls_back_to_reasoning_content(monkeypatch):
    """DeepSeek-style reasoning models emit `reasoning_content` and may leave
    `content` empty under a tight max_tokens. Bridge must return it."""
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={
            "choices": [{"message": {"content": "", "reasoning_content": "a fetal ultrasound"}}],
        }),
    )
    out = openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="deepseek-reasoner", api_key="k")
    assert out == "a fetal ultrasound"


def test_describe_falls_back_to_reasoning_field(monkeypatch):
    """OpenRouter-style reasoning models expose `reasoning`. Bridge must return it."""
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={
            "choices": [{"message": {"content": "   ", "reasoning": "via reasoning field"}}],
        }),
    )
    out = openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="qwen3", api_key="k")
    assert out == "via reasoning field"


def test_describe_prefers_content_over_reasoning(monkeypatch):
    """When both `content` and a reasoning field are present, `content` wins."""
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={
            "choices": [{"message": {"content": "final", "reasoning_content": "thinking..."}}],
        }),
    )
    out = openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m", api_key="k")
    assert out == "final"


def test_describe_missing_choices_returns_empty(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={"id": "x"}),
    )
    assert openai_client.describe("B", "q", base_url="https://api.openai.com/v1", model="m", api_key="k") == ""


def test_describe_images_sends_all_images(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["payload"] = json
        return _resp(200, json_body={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(openai_client.requests, "post", fake_post)
    out = openai_client.describe_images(
        ["AAA", "BBB"], "describe both tiles",
        base_url="https://api.openai.com/v1", model="gpt-4o", api_key="k",
    )
    assert out == "ok"
    content = captured["payload"]["messages"][0]["content"]
    # text part first, then one image_url per image, in order.
    assert content[0] == {"type": "text", "text": "describe both tiles"}
    assert content[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    assert content[2] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}
    assert captured["payload"]["max_tokens"] == 1024


def test_describe_images_empty_list_raises(monkeypatch):
    monkeypatch.setattr(
        openai_client.requests, "post",
        lambda *a, **k: _resp(200, json_body={"choices": [{"message": {"content": "x"}}]}),
    )
    with pytest.raises(ValueError):
        openai_client.describe_images([], "q", base_url="https://api.openai.com/v1", model="m", api_key="k")