from __future__ import annotations

from famas.llm import MimoClient, MockLLMClient, OpenAIClient, build_llm_client
from famas.utils.config_utils import LLMConfig


def test_build_llm_client_returns_mock_client() -> None:
    client = build_llm_client(LLMConfig(provider="mock", model="mock-model"))

    assert isinstance(client, MockLLMClient)


def test_build_llm_client_returns_mimo_client_from_env(monkeypatch) -> None:
    monkeypatch.setenv("MIMO_API_KEY", "tp-demo")

    client = build_llm_client(
        LLMConfig(
            provider="mimo",
            model="mimo-demo",
            api_key_env="MIMO_API_KEY",
        )
    )

    assert isinstance(client, MimoClient)
    assert client.api_key == "tp-demo"
    assert client.base_url == MimoClient.DEFAULT_BASE_URL


def test_build_llm_client_returns_openai_client_from_inline_key() -> None:
    client = build_llm_client(
        LLMConfig(
            provider="openai",
            model="gpt-demo",
            api_key="sk-demo",
            base_url="https://api.openai.com/v1",
        )
    )

    assert isinstance(client, OpenAIClient)
    assert client.api_key == "sk-demo"
    assert client.base_url == "https://api.openai.com/v1"


def test_build_llm_client_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("MIMO_API_KEY", raising=False)

    try:
        build_llm_client(LLMConfig(provider="mimo", model="mimo-demo", api_key_env="MIMO_API_KEY"))
    except ValueError as exc:
        assert "Missing API key" in str(exc)
    else:
        raise AssertionError("Expected ValueError when API key is missing.")
