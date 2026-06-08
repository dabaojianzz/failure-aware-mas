from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any

from famas.core.schemas import AgentOutput, TaskExample
from famas.llm.base_client import BaseLLMClient, LLMResponse
from famas.llm.mock_client import MockLLMClient


class BaseAgent(ABC):
    role: str = "base"
    prompt_template: str = "{prompt}"

    def __init__(
        self,
        agent_id: str,
        llm_client: BaseLLMClient | None = None,
        prompt_template: str | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.llm_client = llm_client or MockLLMClient()
        if prompt_template is not None:
            self.prompt_template = prompt_template

    def run(self, task: TaskExample, context: dict[str, Any] | None = None) -> AgentOutput:
        context = context or {}
        started = time.perf_counter()
        raw_text = ""
        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        error_message: str | None = None
        try:
            response, payload = self._generate_with_json_retry(task, context)
            raw_text = response.raw_text
            token_usage = {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "total_tokens": response.total_tokens,
            }
            content = self.postprocess(payload, task, context)
        except Exception as exc:
            error_message = str(exc)
            content = self.postprocess(
                {
                    "status": "failed",
                    "failure_types": ["agent_runtime_failure"],
                    "error_message": error_message,
                },
                task,
                context,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        content.setdefault("latency_ms", latency_ms)
        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            status=content.get("status", "success"),
            content=content,
            raw_text=raw_text,
            confidence=content.get("confidence"),
            token_usage=token_usage,
            error_message=error_message or content.get("error_message"),
        )

    def _generate_with_json_retry(
        self,
        task: TaskExample,
        context: dict[str, Any],
    ) -> tuple[LLMResponse, dict[str, Any]]:
        llm_context = self.build_context(task, context)
        prompt = self.build_prompt(task, context)
        response = self.llm_client.generate_text(
            system_prompt=self.system_prompt(),
            user_prompt=prompt,
            role=self.role,
            context=llm_context,
        )
        payload = self._coerce_json(response)
        if payload is not None:
            return response, payload

        retry_prompt = (
            prompt
            + "\n\nRetry once. The previous output was not valid JSON. Return JSON only using double-quoted keys."
        )
        retry_response = self.llm_client.generate_text(
            system_prompt=self.system_prompt(),
            user_prompt=retry_prompt,
            role=self.role,
            context=llm_context | {"json_retry": True},
        )
        retry_payload = self._coerce_json(retry_response)
        if retry_payload is not None:
            return retry_response, retry_payload
        return retry_response, {
            "status": "failed",
            "failure_types": ["json_format_failure"],
            "error_message": "invalid_json_after_retry",
        }

    def _coerce_json(self, response: LLMResponse) -> dict[str, Any] | None:
        if isinstance(response.content, dict):
            return response.content
        try:
            parsed = json.loads(response.raw_text)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def system_prompt(self) -> str:
        return (
            f"You are the {self.role} agent. "
            "You must return one valid JSON object and no surrounding commentary."
        )

    def build_context(self, task: TaskExample, context: dict[str, Any]) -> dict[str, Any]:
        upstream_outputs = context.get("upstream_outputs", [])
        llm_context = {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "task_answer": task.answer,
            "task_tests": task.tests,
            "task_metadata": task.metadata,
            "upstream_outputs": upstream_outputs,
        }
        if upstream_outputs:
            llm_context["latest_output"] = upstream_outputs[-1]
            for output in reversed(upstream_outputs):
                if output.get("final_answer"):
                    llm_context["candidate_answer"] = output["final_answer"]
                    break
                if output.get("refined_answer"):
                    llm_context["candidate_answer"] = output["refined_answer"]
                    break
                if output.get("answer"):
                    llm_context["candidate_answer"] = output["answer"]
                    break
            for output in reversed(upstream_outputs):
                if output.get("final_code"):
                    llm_context["candidate_code"] = output["final_code"]
                    break
                if output.get("refined_code"):
                    llm_context["candidate_code"] = output["refined_code"]
                    break
                if output.get("code"):
                    llm_context["candidate_code"] = output["code"]
                    break
        llm_context.update({key: value for key, value in context.items() if key != "upstream_outputs"})
        return llm_context

    @abstractmethod
    def build_prompt(self, task: TaskExample, context: dict[str, Any]) -> str:
        raise NotImplementedError

    def postprocess(self, payload: dict[str, Any], task: TaskExample, context: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            payload = {
                "status": "failed",
                "failure_types": ["json_format_failure"],
                "error_message": "non_json_output",
            }
        payload.setdefault("status", "success")
        if payload["status"] not in {"success", "failed"}:
            payload["status"] = "failed" if payload["status"] in {"failure", "error"} else "success"
        return payload

    def _coerce_optional_string(self, value: Any, *, default: str = "") -> str:
        if value is None:
            return default
        if isinstance(value, str):
            return value
        return str(value)

    def _coerce_list_of_strings(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [self._coerce_optional_string(item) for item in value]
        if isinstance(value, dict):
            return [f"{key}={value[key]}" for key in value]
        return [self._coerce_optional_string(value)]

    def _coerce_bool(self, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "y", "pass"}
        return bool(value)

    def _coerce_multiline_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            return "\n".join(self._coerce_optional_string(item) for item in value)
        return self._coerce_optional_string(value)
