from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class AggregatorAgent(BaseAgent):
    role = "aggregator"
    prompt_template = (
        "Aggregate outputs into a final response.\n"
        "Task type: {task_type}\n"
        "Task: {prompt}\n"
        "Upstream outputs: {upstream_outputs}\n"
        "Return JSON with final_answer, final_code, used_subtasks, conflicts_found, confidence."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        return self.prompt_template.format(
            task_type=task.task_type,
            prompt=task.prompt,
            upstream_outputs=context.get("upstream_outputs", []),
        )

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["final_answer"] = self._coerce_optional_string(payload.get("final_answer"))
        payload["final_code"] = self._coerce_optional_string(payload.get("final_code"))
        payload["used_subtasks"] = self._coerce_list_of_strings(payload.get("used_subtasks"))
        conflicts = payload.get("conflicts_found")
        if isinstance(conflicts, bool):
            payload["conflicts_found"] = [] if not conflicts else ["unspecified_conflict"]
        else:
            payload["conflicts_found"] = self._coerce_list_of_strings(conflicts)
        confidence = payload.get("confidence")
        if confidence is not None:
            try:
                payload["confidence"] = float(confidence)
            except (TypeError, ValueError):
                payload["confidence"] = 0.0
        return payload
