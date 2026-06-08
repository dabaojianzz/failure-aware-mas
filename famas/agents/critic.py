from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class CriticAgent(BaseAgent):
    role = "critic"
    prompt_template = (
        "Critique the target output.\n"
        "Task: {prompt}\n"
        "Target node: {target_node}\n"
        "Candidate: {candidate}\n"
        "Return JSON with target_node, verdict, failure_types, reason, repair_suggestion."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        candidate = context.get("upstream_outputs", [])[-1] if context.get("upstream_outputs") else {}
        return self.prompt_template.format(
            prompt=task.prompt,
            target_node=context.get("target_node", "unknown"),
            candidate=candidate,
        )

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["target_node"] = self._coerce_optional_string(payload.get("target_node"))
        verdict = payload.get("verdict")
        if isinstance(verdict, bool):
            payload["verdict"] = "pass" if verdict else "fail"
        else:
            verdict_text = self._coerce_optional_string(verdict).strip().lower()
            payload["verdict"] = "pass" if verdict_text in {"pass", "passed", "true", "yes", "correct"} else "fail"
        payload["failure_types"] = self._coerce_list_of_strings(payload.get("failure_types"))
        payload["reason"] = self._coerce_multiline_text(payload.get("reason"))
        payload["repair_suggestion"] = self._coerce_multiline_text(payload.get("repair_suggestion"))
        return payload
