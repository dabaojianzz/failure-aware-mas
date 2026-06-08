from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class RefinerAgent(BaseAgent):
    role = "refiner"
    prompt_template = (
        "Refine the candidate using critique or verifier feedback.\n"
        "Task: {prompt}\n"
        "Upstream outputs: {upstream_outputs}\n"
        "Return JSON with refined_answer, refined_code, changes, confidence."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        return self.prompt_template.format(prompt=task.prompt, upstream_outputs=context.get("upstream_outputs", []))

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["refined_answer"] = self._coerce_optional_string(payload.get("refined_answer"))
        payload["refined_code"] = self._coerce_multiline_text(payload.get("refined_code"))
        payload["changes"] = self._coerce_list_of_strings(payload.get("changes"))
        confidence = payload.get("confidence")
        if confidence is not None:
            try:
                payload["confidence"] = float(confidence)
            except (TypeError, ValueError):
                payload["confidence"] = 0.0
        return payload
