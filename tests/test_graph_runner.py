from famas.agents.aggregator import AggregatorAgent
from famas.agents.base_agent import BaseAgent
from famas.agents.critic import CriticAgent
from famas.agents.planner import PlannerAgent
from famas.agents.solver import SolverAgent
from famas.core.schemas import AgentGraph, AgentNode, TaskExample
from famas.graph.graph_runner import GraphRunner
from famas.graph.graph_templates import build_graph_from_template
from famas.llm.mock_client import MockLLMClient


def test_graph_runner_produces_trace_and_final_output() -> None:
    client = MockLLMClient()
    registry = {
        "planner": PlannerAgent("planner", client),
        "solver": SolverAgent("solver", client),
        "critic": CriticAgent("critic", client),
        "aggregator": AggregatorAgent("aggregator", client),
    }
    graph = build_graph_from_template("planner_solver_critic", registry)
    runner = GraphRunner(agent_registry=registry)
    task = TaskExample(
        task_id="gsm8k-1",
        task_type="math",
        prompt="If Alice has 2 apples and buys 3 more, how many apples does she have?",
        answer="5",
        tests=None,
        metadata={"dataset": "gsm8k"},
    )

    result = runner.run(task=task, graph=graph)

    assert result.final_output["final_answer"] == "5"
    assert result.node_outputs["aggregator"].status == "success"
    assert len(result.node_outputs) == 4
    assert list(result.node_outputs.keys()) == [
        "planner",
        "solver",
        "critic",
        "aggregator",
    ]
    assert len(result.edge_messages) == 3
    assert result.metrics["total_tokens"] > 0


class FailingAgent(BaseAgent):
    role = "failing"

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        return f"Fail for task: {task.prompt}"

    def run(self, task: TaskExample, context: dict | None = None):
        output = super().run(task, context)
        output.status = "failed"
        output.content = {
            "status": "failed",
            "failure_types": ["synthetic_failure"],
            "error_message": "synthetic failure",
        }
        return output


class EchoAgent(BaseAgent):
    role = "echo"

    def build_prompt(self, task: TaskExample, context: dict) -> str:
        return f"Echo task: {task.prompt}"

    def run(self, task: TaskExample, context: dict | None = None):
        output = super().run(task, context)
        upstream = (context or {}).get("upstream_outputs", [])
        output.content = {
            "status": "success",
            "final_answer": task.answer or "",
            "seen_upstream_count": len(upstream),
        }
        return output


def test_graph_runner_records_failure_and_continues() -> None:
    client = MockLLMClient()
    registry = {
        "planner": PlannerAgent("planner", client),
        "failing": FailingAgent("failing", client),
        "echo": EchoAgent("echo", client),
    }
    graph = AgentGraph(
        graph_id="failure_continue_graph",
        nodes={
            "planner": AgentNode("planner", "planner", "planner: {prompt}", {}),
            "failing": AgentNode("failing", "failing", "failing: {prompt}", {}),
            "echo": AgentNode("echo", "echo", "echo: {prompt}", {}),
        },
        edges=[("planner", "failing"), ("failing", "echo")],
        entry_node="planner",
        exit_node="echo",
    )
    task = TaskExample(
        task_id="t-fail",
        task_type="math",
        prompt="1+1=?",
        answer="2",
        tests=None,
        metadata={},
    )

    result = GraphRunner(agent_registry=registry).run(task=task, graph=graph)

    assert result.node_outputs["failing"].status == "failed"
    assert result.node_outputs["echo"].status == "success"
    assert result.final_output["final_answer"] == "2"
    assert len(result.failures) == 1
    assert result.failures[0].node_id == "failing"


def test_graph_runner_verbose_prints_execution_steps(capsys) -> None:
    client = MockLLMClient()
    registry = {
        "planner": PlannerAgent("planner", client),
        "solver": SolverAgent("solver", client),
        "aggregator": AggregatorAgent("aggregator", client),
    }
    graph = AgentGraph(
        graph_id="verbose_graph",
        nodes={
            "planner": AgentNode("planner", "planner", "planner: {prompt}", {}),
            "solver": AgentNode("solver", "solver", "solver: {prompt}", {}),
            "aggregator": AgentNode("aggregator", "aggregator", "aggregator: {prompt}", {}),
        },
        edges=[("planner", "solver"), ("solver", "aggregator")],
        entry_node="planner",
        exit_node="aggregator",
    )
    task = TaskExample(
        task_id="t-verbose",
        task_type="math",
        prompt="2+3=?",
        answer="5",
        tests=None,
        metadata={},
    )

    GraphRunner(agent_registry=registry, verbose=True).run(task=task, graph=graph)
    captured = capsys.readouterr()

    assert "Executing node=planner" in captured.out
    assert "Executing node=solver" in captured.out
    assert "Completed graph=verbose_graph" in captured.out
