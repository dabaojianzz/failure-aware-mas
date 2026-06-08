from __future__ import annotations

import json

from famas.agents.base_agent import BaseAgent
from famas.core.schemas import AgentOutput, TaskExample
from famas.evaluation.code_runner import CodeRunner


class VerifierAgent(BaseAgent):
    role = "verifier"
    prompt_template = (
        "Verify the candidate solution.\n"
        "Task type: {task_type}\n"
        "Task: {prompt}\n"
        "Candidate: {candidate}\n"
        "Return JSON with verdict, checked_items, detected_errors, can_accept."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        candidate = context.get("upstream_outputs", [])[-1] if context.get("upstream_outputs") else {}
        return self.prompt_template.format(task_type=task.task_type, prompt=task.prompt, candidate=candidate)

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        verdict = payload.get("verdict")
        if isinstance(verdict, bool):
            payload["verdict"] = "pass" if verdict else "fail"
        else:
            verdict_text = self._coerce_optional_string(verdict).strip().lower()
            payload["verdict"] = "pass" if verdict_text in {"pass", "passed", "true", "yes", "correct"} else "fail"
        payload["checked_items"] = self._coerce_list_of_strings(payload.get("checked_items"))
        payload["detected_errors"] = self._coerce_list_of_strings(payload.get("detected_errors"))
        payload["can_accept"] = self._coerce_bool(payload.get("can_accept"))
        return payload

    def run(self, task: TaskExample, context: dict[str, object] | None = None) -> AgentOutput:
        context = context or {}
        if task.task_type != "code":
            return super().run(task, context)

        upstream_outputs = context.get("upstream_outputs", [])
        candidate_code = ""
        for output in reversed(upstream_outputs):
            if output.get("refined_code"):
                candidate_code = output["refined_code"]
                break
            if output.get("final_code"):
                candidate_code = output["final_code"]
                break
            if output.get("code"):
                candidate_code = output["code"]
                break

        result = CodeRunner().run(candidate_code, task.tests or [])
        payload = {
            "status": "success",
            "verdict": "pass" if result.passed else "fail",
            "checked_items": ["syntax", "unit_tests"],
            "detected_errors": [] if result.passed else [result.error_message or "test_failure"],
            "can_accept": result.passed,
        }
        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            status="success",
            content=payload,
            raw_text=json.dumps(payload, ensure_ascii=True),
            confidence=1.0 if result.passed else 0.0,
            token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            error_message=None,
        )
