from __future__ import annotations

import json
from urllib import error as urllib_error
from urllib import request as urllib_request
from typing import Any

from famas.llm.base_client import BaseLLMClient, LLMResponse


class OpenAIClient(BaseLLMClient):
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
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        try:
            client = self._build_client()
        except ImportError:
            return self._generate_json_via_http(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                role=role,
                context=context,
            )

        response = client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        raw_text = self._extract_text(response)
        content = self._try_parse_json(raw_text)
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        metadata = {"role": role}
        if context:
            metadata["task_type"] = context.get("task_type")
        return LLMResponse(
            content=content,
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model_name=self.model_name,
            metadata=metadata,
        )

    def _generate_json_via_http(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if not self.base_url:
            raise ValueError("base_url is required for HTTP fallback mode.")

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        request = urllib_request.Request(
            url=self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(f"Network error: {exc.reason}") from exc

        response_payload = json.loads(body)
        raw_text = self._extract_text_from_dict(response_payload)
        usage = response_payload.get("usage", {}) or {}
        metadata = {"role": role}
        if context:
            metadata["task_type"] = context.get("task_type")
        return LLMResponse(
            content=self._try_parse_json(raw_text),
            raw_text=raw_text,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            model_name=self.model_name,
            metadata=metadata,
        )

    def _build_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAI-compatible providers. Install it with `pip install openai`."
            ) from exc

        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": self.timeout_seconds,
            "max_retries": self.max_retries,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        return OpenAI(**client_kwargs)

    def _extract_text(self, response: Any) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                else:
                    text = getattr(item, "text", None)
                    if text:
                        parts.append(str(text))
            return "\n".join(parts).strip()
        return str(content).strip()

    def _extract_text_from_dict(self, payload: dict[str, Any]) -> str:
        choices = payload.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
            return "\n".join(parts).strip()
        return str(content).strip()

    def _try_parse_json(self, raw_text: str) -> dict[str, Any] | None:
        candidate = self._strip_json_fence(raw_text)
        try:
            parsed = json.loads(candidate)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _strip_json_fence(self, raw_text: str) -> str:
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            return "\n".join(lines).strip()
        return text
