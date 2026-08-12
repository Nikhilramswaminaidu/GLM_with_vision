"""Tests for llm_client — the provider dispatcher.

llm_client reads VISION_PROVIDER at call time and routes to ollama_client
(default, back-compat) or openai_client, pulling base_url/api_key/model from
the right config vars so callers don't have to. Unknown provider -> RuntimeError
(surfaced by the tool layer as a Vision bridge error: string).
"""

from unittest import mock

import pytest

from vision_bridge import config, llm_client, ollama_client, openai_client


def test_describe_routes_to_ollama_by_default(monkeypatch):
    ollama_mock = mock.MagicMock(return_value="ollama answer")
    openai_mock = mock.MagicMock(return_value="openai answer")
    monkeypatch.setattr(ollama_client, "describe", ollama_mock)
    monkeypatch.setattr(openai_client, "describe", openai_mock)

    out = llm_client.describe("B", "q", max_tokens=512, timeout=30.0)

    assert out == "ollama answer"
    ollama_mock.assert_called_once()
    _, kwargs = ollama_mock.call_args
    assert kwargs["ollama_url"] == config.OLLAMA_URL
    assert kwargs["model"] == config.VISION_MODEL
    assert kwargs["api_key"] == config.OLLAMA_API_KEY
    assert kwargs["max_tokens"] == 512
    assert kwargs["timeout"] == 30.0
    # ollama_client.describe has no `mime` param — the dispatcher must not pass it.
    assert "mime" not in kwargs
    openai_mock.assert_not_called()


def test_describe_routes_to_openai_when_provider_openai(monkeypatch):
    monkeypatch.setattr(config, "VISION_PROVIDER", "openai")
    ollama_mock = mock.MagicMock(return_value="ollama answer")
    openai_mock = mock.MagicMock(return_value="openai answer")
    monkeypatch.setattr(ollama_client, "describe", ollama_mock)
    monkeypatch.setattr(openai_client, "describe", openai_mock)

    out = llm_client.describe("B", "q", max_tokens=512, timeout=30.0, mime="image/jpeg")

    assert out == "openai answer"
    openai_mock.assert_called_once()
    _, kwargs = openai_mock.call_args
    assert kwargs["base_url"] == config.VISION_BASE_URL
    assert kwargs["model"] == config.VISION_MODEL
    assert kwargs["api_key"] == config.VISION_API_KEY
    assert kwargs["max_tokens"] == 512
    assert kwargs["timeout"] == 30.0
    assert kwargs["mime"] == "image/jpeg"
    ollama_mock.assert_not_called()


def test_describe_images_routes_to_openai_passing_mime(monkeypatch):
    monkeypatch.setattr(config, "VISION_PROVIDER", "openai")
    openai_mock = mock.MagicMock(return_value="frames narrative")
    monkeypatch.setattr(openai_client, "describe_images", openai_mock)

    out = llm_client.describe_images(["A", "B"], "describe these", mime="image/jpeg")

    assert out == "frames narrative"
    _, kwargs = openai_mock.call_args
    assert kwargs["mime"] == "image/jpeg"
    assert kwargs["model"] == config.VISION_MODEL


def test_describe_images_routes_to_ollama_without_mime(monkeypatch):
    ollama_mock = mock.MagicMock(return_value="ok")
    monkeypatch.setattr(ollama_client, "describe_images", ollama_mock)

    llm_client.describe_images(["A"], "q")

    _, kwargs = ollama_mock.call_args
    assert "mime" not in kwargs


def test_unknown_provider_raises_runtime_error(monkeypatch):
    monkeypatch.setattr(config, "VISION_PROVIDER", "bogus")
    with pytest.raises(RuntimeError) as exc:
        llm_client.describe("B", "q")
    assert "bogus" in str(exc.value).lower() or "VISION_PROVIDER" in str(exc.value)


def test_describe_propagates_client_connection_error(monkeypatch):
    # The typed-exception contract must survive the dispatch hop so the tool
    # layer still maps ConnectionError -> "Vision bridge error:".
    monkeypatch.setattr(ollama_client, "describe", mock.MagicMock(side_effect=ConnectionError("boom")))
    with pytest.raises(ConnectionError):
        llm_client.describe("B", "q")