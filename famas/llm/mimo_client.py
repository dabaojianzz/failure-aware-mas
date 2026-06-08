from __future__ import annotations

from famas.llm.openai_client import OpenAIClient


class MimoClient(OpenAIClient):
    DEFAULT_BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"

    def __init__(
        self,
        *,
        model_name: str,
        api_key: str,
        base_url: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url or self.DEFAULT_BASE_URL,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
