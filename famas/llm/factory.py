from __future__ import annotations

import os

from famas.llm.base_client import BaseLLMClient
from famas.llm.mimo_client import MimoClient
from famas.llm.mock_client import MockLLMClient
from famas.llm.openai_client import OpenAIClient
from famas.utils.config_utils import LLMConfig


def build_llm_client(config: LLMConfig) -> BaseLLMClient:
    provider = config.provider.lower()
    if provider == "mock":
        return MockLLMClient(model_name=config.model)

    api_key = config.api_key or _load_api_key_from_env(config.api_key_env)
    if not api_key:
        raise ValueError(
            f"Missing API key for provider={config.provider}. Set llm.api_key or configure llm.api_key_env."
        )

    client_kwargs = {
        "model_name": config.model,
        "api_key": api_key,
        "base_url": config.base_url,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "timeout_seconds": config.timeout_seconds,
        "max_retries": config.max_retries,
    }
    if provider == "openai":
        return OpenAIClient(**client_kwargs)
    if provider == "mimo":
        return MimoClient(**client_kwargs)
    raise ValueError(f"Unsupported llm provider: {config.provider}")


def _load_api_key_from_env(api_key_env: str | None) -> str | None:
    if not api_key_env:
        return None
    value = os.getenv(api_key_env)
    return value.strip() if value else None
