from famas.agents.base_agent import BaseAgent
from famas.core.schemas import TaskExample


class PlannerAgent(BaseAgent):
    role = "planner"
    prompt_template = (
        "Analyze the task.\n"
        "Task type: {task_type}\n"
        "Task: {prompt}\n"
        "Return JSON with task_summary, subtasks, assumptions, risk_points."
    )

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        return self.prompt_template.format(task_type=task.task_type, prompt=task.prompt)

    def postprocess(self, payload: dict, task: TaskExample, context: dict) -> dict:
        payload = super().postprocess(payload, task, context)
        payload["task_summary"] = self._coerce_optional_string(payload.get("task_summary"))
        payload["assumptions"] = self._coerce_list_of_strings(payload.get("assumptions"))
        payload["risk_points"] = self._coerce_list_of_strings(payload.get("risk_points"))

        raw_subtasks = payload.get("subtasks")
        normalized_subtasks = []
        if isinstance(raw_subtasks, list):
            for index, item in enumerate(raw_subtasks, start=1):
                if isinstance(item, dict):
                    normalized_subtasks.append(
                        {
                            "id": self._coerce_optional_string(item.get("id"), default=f"s{index}"),
                            "description": self._coerce_optional_string(item.get("description")),
                            "required_inputs": self._coerce_list_of_strings(item.get("required_inputs")),
                            "expected_output": self._coerce_optional_string(item.get("expected_output")),
                            "dependencies": self._coerce_list_of_strings(item.get("dependencies")),
                        }
                    )
                else:
                    normalized_subtasks.append(
                        {
                            "id": f"s{index}",
                            "description": self._coerce_optional_string(item),
                            "required_inputs": [],
                            "expected_output": "",
                            "dependencies": [],
                        }
                    )
        payload["subtasks"] = normalized_subtasks
        return payload
