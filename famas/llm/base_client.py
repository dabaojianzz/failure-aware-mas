from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    content: dict[str, Any] | None
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    model_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class BaseLLMClient(ABC):
    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        return self.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            role=role,
            context=context,
        )

    @abstractmethod
    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError
