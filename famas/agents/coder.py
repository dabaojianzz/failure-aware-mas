from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class CoderAgent(BaseAgent):
    role = "coder"
    prompt_template = (
        "Generate Python code.\n"
        "Task: {prompt}\n"
        "Planner output: {planner_output}\n"
        "Return JSON with code, reasoning_summary, edge_cases_considered, confidence."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        planner_output = next((item for item in context.get("upstream_outputs", []) if "subtasks" in item), {})
        return self.prompt_template.format(prompt=task.prompt, planner_output=planner_output)

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["code"] = self._coerce_multiline_text(payload.get("code"))
        payload["reasoning_summary"] = self._coerce_optional_string(payload.get("reasoning_summary"))
        payload["edge_cases_considered"] = self._coerce_list_of_strings(payload.get("edge_cases_considered"))
        confidence = payload.get("confidence")
        if confidence is not None:
            try:
                payload["confidence"] = float(confidence)
            except (TypeError, ValueError):
                payload["confidence"] = 0.0
        return payload
