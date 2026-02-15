"""Tests for src.llm_client — provider-specific client behavior."""

import json

from src.llm_client import LLMClient
import src.llm_client as llm_client_module


def test_ollama_initializes_without_api_key():
    cfg = {
        "providers": {
            "ollama": {
                "model": "llama3.1:8b",
                "base_url": "http://localhost:11434",
                "temperature": 0.0,
                "max_tokens": 1024,
            }
        },
        "processing": {"max_retries": 0, "retry_delay_seconds": 0},
    }

    client = LLMClient(provider="ollama", _config=cfg)

    assert client.provider == "ollama"
    assert client.model == "llama3.1:8b"
    assert client._client == "http://localhost:11434"


def test_ollama_complete_parses_chat_response(monkeypatch):
    cfg = {
        "providers": {
            "ollama": {
                "model": "llama3.1:8b",
                "base_url": "http://localhost:11434",
                "temperature": 0.0,
                "max_tokens": 1024,
            }
        },
        "processing": {"max_retries": 0, "retry_delay_seconds": 0},
    }
    client = LLMClient(provider="ollama", _config=cfg)

    class FakeHTTPResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return json.dumps(
                {
                    "model": "llama3.1:8b",
                    "message": {"role": "assistant", "content": '["CA","NY"]'},
                    "prompt_eval_count": 33,
                    "eval_count": 7,
                    "done": True,
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout):
        assert req.full_url == "http://localhost:11434/api/chat"
        assert timeout == 120
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["model"] == "llama3.1:8b"
        assert payload["stream"] is False
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][1]["role"] == "user"
        return FakeHTTPResponse()

    monkeypatch.setattr(llm_client_module.urllib_request, "urlopen", fake_urlopen)

    response = client.complete("system-prompt", "user-prompt")
    assert response.text == '["CA","NY"]'
    assert response.input_tokens == 33
    assert response.output_tokens == 7
    assert response.provider == "ollama"
    assert response.model == "llama3.1:8b"
