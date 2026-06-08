from __future__ import annotations

from famas.agents.aggregator import AggregatorAgent
from famas.agents.coder import CoderAgent
from famas.agents.critic import CriticAgent
from famas.agents.planner import PlannerAgent
from famas.agents.refiner import RefinerAgent
from famas.agents.solver import SolverAgent
from famas.agents.verifier import VerifierAgent
from famas.core.schemas import TaskExample


def test_planner_normalizes_string_subtasks_into_structured_items() -> None:
    agent = PlannerAgent("planner")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "task_summary": "add numbers",
            "subtasks": ["identify 2", "identify 3", "sum them"],
            "assumptions": ["normal arithmetic"],
            "risk_points": ["calculation mistake"],
        },
        task,
        {},
    )

    assert normalized["status"] == "success"
    assert isinstance(normalized["subtasks"], list)
    assert normalized["subtasks"][0]["id"] == "s1"
    assert normalized["subtasks"][0]["description"] == "identify 2"
    assert normalized["subtasks"][0]["required_inputs"] == []
    assert normalized["subtasks"][0]["dependencies"] == []


def test_solver_normalizes_numeric_answer_and_dict_used_inputs() -> None:
    agent = SolverAgent("solver")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "subtask_id": 1,
            "answer": 5,
            "reasoning_summary": "2+3=5",
            "used_inputs": {"initial_apples": 2, "bought_apples": 3},
            "confidence": 1.0,
        },
        task,
        {},
    )

    assert normalized["subtask_id"] == "1"
    assert normalized["answer"] == "5"
    assert normalized["used_inputs"] == ["initial_apples=2", "bought_apples=3"]


def test_aggregator_normalizes_scalar_and_boolean_fields() -> None:
    agent = AggregatorAgent("aggregator")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "final_answer": 5,
            "final_code": "success",
            "used_subtasks": "task_1",
            "conflicts_found": False,
            "confidence": 1.0,
        },
        task,
        {},
    )

    assert normalized["final_answer"] == "5"
    assert normalized["used_subtasks"] == ["task_1"]
    assert normalized["conflicts_found"] == []


def test_verifier_normalizes_boolean_and_scalar_fields_for_math() -> None:
    agent = VerifierAgent("verifier")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "verdict": True,
            "checked_items": "final_answer",
            "detected_errors": None,
            "can_accept": "yes",
        },
        task,
        {},
    )

    assert normalized["verdict"] == "pass"
    assert normalized["checked_items"] == ["final_answer"]
    assert normalized["detected_errors"] == []
    assert normalized["can_accept"] is True


def test_coder_normalizes_code_and_edge_cases() -> None:
    agent = CoderAgent("coder")
    task = TaskExample(task_id="t1", task_type="code", prompt="write add", answer=None, tests=["assert add(2,3)==5"], metadata={})

    normalized = agent.postprocess(
        {
            "code": ["def add(a, b):", "    return a + b"],
            "reasoning_summary": 123,
            "edge_cases_considered": "negative numbers",
            "confidence": "0.9",
        },
        task,
        {},
    )

    assert normalized["code"] == "def add(a, b):\n    return a + b"
    assert normalized["reasoning_summary"] == "123"
    assert normalized["edge_cases_considered"] == ["negative numbers"]
    assert normalized["confidence"] == 0.9


def test_critic_normalizes_verdict_and_failure_types() -> None:
    agent = CriticAgent("critic")
    task = TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "target_node": 7,
            "verdict": False,
            "failure_types": "reasoning_issue",
            "reason": ["bad logic"],
            "repair_suggestion": None,
        },
        task,
        {},
    )

    assert normalized["target_node"] == "7"
    assert normalized["verdict"] == "fail"
    assert normalized["failure_types"] == ["reasoning_issue"]
    assert normalized["reason"] == "bad logic"
    assert normalized["repair_suggestion"] == ""


def test_refiner_normalizes_refined_fields_and_changes() -> None:
    agent = RefinerAgent("refiner")
    task = TaskExample(task_id="t1", task_type="code", prompt="write add", answer=None, tests=None, metadata={})

    normalized = agent.postprocess(
        {
            "refined_answer": 5,
            "refined_code": ["def add(a, b):", "    return a + b"],
            "changes": {"fix": "normalized code"},
            "confidence": "1.0",
        },
        task,
        {},
    )

    assert normalized["refined_answer"] == "5"
    assert normalized["refined_code"] == "def add(a, b):\n    return a + b"
    assert normalized["changes"] == ["fix=normalized code"]
    assert normalized["confidence"] == 1.0
