import json
from io import BytesIO

import pytest

from evallab.providers import OpenAICompatibleChat


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_openai_compatible_adapter_builds_request_and_returns_text(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse({"choices": [{"message": {"content": "Paris"}}]})

    monkeypatch.setattr("evallab.providers.urlopen", fake_urlopen)
    model = OpenAICompatibleChat("test-model", api_key="secret", base_url="https://example.test/v1")
    assert model("What is the capital of France?") == "Paris"
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer secret"
    assert captured["body"]["model"] == "test-model"
    assert captured["timeout"] == 30.0


def test_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAICompatibleChat("model")


def test_provider_rejects_empty_prompt():
    model = OpenAICompatibleChat("model", api_key="secret")
    with pytest.raises(ValueError, match="prompt"):
        model(" ")


def test_provider_rejects_malformed_response(monkeypatch):
    monkeypatch.setattr(
        "evallab.providers.urlopen",
        lambda *args, **kwargs: FakeResponse({"unexpected": []}),
    )
    model = OpenAICompatibleChat("model", api_key="secret")
    with pytest.raises(RuntimeError, match="missing choices"):
        model("hello")
