import json

from famas.agents.aggregator import AggregatorAgent
from famas.agents.coder import CoderAgent
from famas.agents.critic import CriticAgent
from famas.agents.planner import PlannerAgent
from famas.agents.refiner import RefinerAgent
from famas.agents.solver import SolverAgent
from famas.agents.verifier import VerifierAgent
from famas.core.schemas import TaskExample
from famas.llm.base_client import BaseLLMClient, LLMResponse


class FlakyJSONClient(BaseLLMClient):
    def __init__(self) -> None:
        self.calls = 0

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict | None = None,
    ) -> LLMResponse:
        return self.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            role=role,
            context=context,
        )

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        role: str,
        context: dict | None = None,
    ) -> LLMResponse:
        self.calls += 1
        raw_text = "not-json" if self.calls == 1 else json.dumps({"answer": "ok", "confidence": 0.9})
        return LLMResponse(
            content=None,
            raw_text=raw_text,
            prompt_tokens=10,
            completion_tokens=5,
            model_name="flaky",
            metadata={"role": role},
        )


def test_base_agent_retries_once_when_json_is_invalid() -> None:
    agent = SolverAgent("solver", FlakyJSONClient())
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    output = agent.run(task, {"upstream_outputs": []})

    assert output.status == "success"
    assert output.content["answer"] == "ok"


def test_planner_agent_output_shape() -> None:
    agent = PlannerAgent("planner")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    output = agent.run(task, {"upstream_outputs": []})

    assert output.status == "success"
    assert "task_summary" in output.content
    assert isinstance(output.content["subtasks"], list)
    assert "assumptions" in output.content
    assert "risk_points" in output.content


def test_solver_agent_output_shape() -> None:
    planner_output = {
        "task_summary": "add numbers",
        "subtasks": [{"id": "s1", "description": "compute sum", "required_inputs": ["2", "3"], "expected_output": "5", "dependencies": []}],
    }
    agent = SolverAgent("solver")
    task = TaskExample(task_id="t1", task_type="math", prompt="If Alice has 2 apples and buys 3 more, how many apples?", answer="5", tests=None, metadata={})

    output = agent.run(task, {"upstream_outputs": [planner_output]})

    assert output.status == "success"
    assert set(["subtask_id", "answer", "reasoning_summary", "used_inputs", "confidence"]).issubset(output.content)


def test_coder_agent_output_shape() -> None:
    planner_output = {
        "task_summary": "write add",
        "subtasks": [{"id": "s1", "description": "implement function", "required_inputs": ["a", "b"], "expected_output": "sum", "dependencies": []}],
    }
    agent = CoderAgent("coder")
    task = TaskExample(task_id="t1", task_type="code", prompt="Write a function add(a, b) that returns the sum.", answer=None, tests=["assert add(2,3)==5"], metadata={})

    output = agent.run(task, {"upstream_outputs": [planner_output]})

    assert output.status == "success"
    assert set(["code", "reasoning_summary", "edge_cases_considered", "confidence"]).issubset(output.content)


def test_critic_verifier_refiner_aggregator_output_shapes() -> None:
    task = TaskExample(task_id="t1", task_type="code", prompt="Write a function add(a, b) that returns the sum.", answer=None, tests=["assert add(2,3)==5"], metadata={})
    upstream = [{"code": "def add(a, b):\n    return a + b\n", "answer": "5", "subtasks": [{"id": "s1"}]}]

    critic = CriticAgent("critic")
    critic_out = critic.run(task, {"upstream_outputs": upstream, "target_node": "coder"})
    assert set(["target_node", "verdict", "failure_types", "reason", "repair_suggestion"]).issubset(critic_out.content)

    verifier = VerifierAgent("verifier")
    verifier_out = verifier.run(task, {"upstream_outputs": upstream})
    assert set(["verdict", "checked_items", "detected_errors", "can_accept"]).issubset(verifier_out.content)

    refiner = RefinerAgent("refiner")
    refiner_out = refiner.run(task, {"upstream_outputs": upstream + [critic_out.content]})
    assert set(["refined_answer", "refined_code", "changes", "confidence"]).issubset(refiner_out.content)

    aggregator = AggregatorAgent("aggregator")
    aggregator_out = aggregator.run(task, {"upstream_outputs": upstream + [refiner_out.content]})
    assert set(["final_answer", "final_code", "used_subtasks", "conflicts_found", "confidence"]).issubset(aggregator_out.content)


def test_verifier_agent_runs_code_tests() -> None:
    task = TaskExample(
        task_id="mbpp-1",
        task_type="code",
        prompt="Write a function add(a, b) that returns the sum.",
        answer=None,
        tests=["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        metadata={},
    )
    upstream = [{"code": "def add(a, b):\n    return a + b\n"}]
    agent = VerifierAgent("verifier")

    output = agent.run(task, {"upstream_outputs": upstream})

    assert output.content["verdict"] == "pass"
    assert output.content["can_accept"] is True
