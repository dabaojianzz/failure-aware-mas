from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class SolverAgent(BaseAgent):
    role = "solver"
    prompt_template = (
        "Solve the task using planner subtasks when available.\n"
        "Task: {prompt}\n"
        "Planner output: {planner_output}\n"
        "Return JSON with subtask_id, answer, reasoning_summary, used_inputs, confidence."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        planner_output = next((item for item in context.get("upstream_outputs", []) if "subtasks" in item), {})
        return self.prompt_template.format(prompt=task.prompt, planner_output=planner_output)

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["subtask_id"] = self._coerce_optional_string(payload.get("subtask_id"))
        payload["answer"] = self._coerce_optional_string(payload.get("answer"))
        payload["reasoning_summary"] = self._coerce_optional_string(payload.get("reasoning_summary"))
        payload["used_inputs"] = self._coerce_list_of_strings(payload.get("used_inputs"))
        confidence = payload.get("confidence")
        if confidence is not None:
            try:
                payload["confidence"] = float(confidence)
            except (TypeError, ValueError):
                payload["confidence"] = 0.0
        return payload
