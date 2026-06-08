from __future__ import annotations

import json
import re
from typing import Any

from famas.llm.base_client import BaseLLMClient, LLMResponse


class MockLLMClient(BaseLLMClient):
    def __init__(self, model_name: str = "mock-llm") -> None:
        self.model_name = model_name

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict[str, Any] | None = None,
    ) -> LLMResponse:
        context = context or {}
        task_type = context.get("task_type", "generic")
        payload = self._build_payload(role=role, user_prompt=user_prompt, task_type=task_type, context=context)
        raw_text = json.dumps(payload, ensure_ascii=True)
        return LLMResponse(
            content=payload,
            raw_text=raw_text,
            prompt_tokens=max(8, len(user_prompt) // 4),
            completion_tokens=max(12, len(raw_text) // 4),
            model_name=self.model_name,
            metadata={"role": role},
        )

    def _build_payload(
        self,
        *,
        role: str,
        user_prompt: str,
        task_type: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        if role == "planner":
            summary = "Analyze quantities and derive the required result." if task_type == "math" else "Analyze function contract and implementation needs."
            return {
                "status": "success",
                "task_summary": summary,
                "subtasks": [
                    {
                        "id": "s1",
                        "description": "Produce the primary solution candidate.",
                        "required_inputs": ["task prompt"],
                        "expected_output": "candidate solution",
                        "dependencies": [],
                    }
                ],
                "assumptions": [],
                "risk_points": [],
                "confidence": 0.82,
            }
        if role == "solver":
            answer = self._solve_math(user_prompt)
            return {
                "status": "success",
                "subtask_id": "s1",
                "answer": answer,
                "reasoning_summary": "Computed the answer from the quantities identified in the task.",
                "used_inputs": self._extract_numeric_inputs(user_prompt),
                "confidence": 0.78,
            }
        if role == "coder":
            code = self._write_code(user_prompt)
            return {
                "status": "success",
                "code": code,
                "reasoning_summary": "Implemented the requested Python function directly from the task contract.",
                "edge_cases_considered": ["empty inputs are not applicable", "negative numbers when arithmetic is involved"],
                "confidence": 0.76,
            }
        if role == "critic":
            target_node = context.get("target_node", "unknown")
            return {
                "status": "success",
                "target_node": target_node,
                "verdict": "pass",
                "failure_types": [],
                "reason": "No major logical issues detected in the candidate output.",
                "repair_suggestion": "",
            }
        if role == "verifier":
            return {
                "status": "success",
                "verdict": "pass",
                "checked_items": ["format", "consistency"],
                "detected_errors": [],
                "can_accept": True,
            }
        if role == "refiner":
            answer = context.get("candidate_answer", "")
            code = context.get("candidate_code", "")
            return {
                "status": "success",
                "refined_answer": answer,
                "refined_code": code,
                "changes": [],
                "confidence": 0.73,
            }
        if role == "aggregator":
            if task_type == "code":
                code = context.get("candidate_code") or self._find_recent_value(context, "code") or ""
                return {
                    "status": "success",
                    "final_answer": "",
                    "final_code": code,
                    "used_subtasks": self._collect_subtask_ids(context),
                    "conflicts_found": [],
                    "confidence": 0.79,
                }
            answer = context.get("candidate_answer") or self._find_recent_value(context, "answer") or self._find_recent_value(context, "final_answer") or self._solve_math(user_prompt)
            return {
                "status": "success",
                "final_answer": answer,
                "final_code": "",
                "used_subtasks": self._collect_subtask_ids(context),
                "conflicts_found": [],
                "confidence": 0.8,
            }
        return {
            "status": "success",
            "message": "mock response",
            "confidence": 0.5,
        }

    def _find_recent_value(self, context: dict[str, Any], key: str) -> Any:
        outputs = context.get("all_upstream_outputs", [])
        for output in reversed(outputs):
            if key in output:
                return output[key]
        return None

    def _solve_math(self, prompt: str) -> str:
        task_prompt = self._extract_task_text(prompt)
        numbers = [int(value) for value in re.findall(r"-?\d+", task_prompt)]
        if not numbers:
            return "0"
        lowered = task_prompt.lower()
        if any(keyword in lowered for keyword in ["gives away", "left", "remain", "remains", "loses"]):
            return str(numbers[0] - sum(numbers[1:]))
        return str(sum(numbers))

    def _write_code(self, prompt: str) -> str:
        lowered = self._extract_task_text(prompt).lower()
        if "add(" in lowered or "sum" in lowered:
            return "def add(a, b):\n    return a + b\n"
        if "square" in lowered:
            return "def square(x):\n    return x * x\n"
        return "def solve(*args, **kwargs):\n    return None\n"

    def _extract_numeric_inputs(self, prompt: str) -> list[str]:
        return re.findall(r"-?\d+", prompt)

    def _collect_subtask_ids(self, context: dict[str, Any]) -> list[str]:
        subtask_ids: list[str] = []
        for output in context.get("upstream_outputs", []):
            for subtask in output.get("subtasks", []):
                subtask_id = subtask.get("id")
                if subtask_id:
                    subtask_ids.append(subtask_id)
            if output.get("subtask_id"):
                subtask_ids.append(output["subtask_id"])
        return list(dict.fromkeys(subtask_ids))

    def _extract_task_text(self, prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("Task: "):
                return line.removeprefix("Task: ").strip()
        return prompt
