import json

from famas.core.schemas import AgentOutput, ExecutionTrace
from famas.evaluation.failure_detector import FailureDetector
from famas.evaluation.metrics import TaskExecutionResult


def make_output(
    agent_id: str,
    role: str,
    content: dict,
    *,
    status: str = "success",
    raw_text: str | None = None,
    token_total: int = 15,
) -> AgentOutput:
    return AgentOutput(
        agent_id=agent_id,
        role=role,
        status=status,
        content=content,
        raw_text=raw_text or str(content),
        confidence=content.get("confidence"),
        token_usage={"prompt_tokens": max(0, token_total - 5), "completion_tokens": 5, "total_tokens": token_total},
        error_message=content.get("error_message"),
    )


def test_failure_detector_captures_reasoning_error_and_verification_miss() -> None:
    trace = ExecutionTrace(
        task_id="gsm8k-1",
        graph_id="g1",
        node_outputs={
            "solver": make_output(
                "solver",
                "solver",
                {
                    "status": "success",
                    "subtask_id": "s1",
                    "answer": "6",
                    "reasoning_summary": "2 + 3 = 6",
                    "used_inputs": ["2", "3"],
                    "confidence": 0.2,
                },
            ),
            "verifier": make_output(
                "verifier",
                "verifier",
                {
                    "status": "success",
                    "verdict": "pass",
                    "checked_items": ["format"],
                    "detected_errors": [],
                    "can_accept": True,
                },
            ),
        },
        edge_messages=[],
        final_output={"status": "success", "final_answer": "6"},
        failures=[],
        metrics={"task_type": "math", "total_tokens": 30, "total_latency_ms": 1.0},
    )
    task_result = TaskExecutionResult(
        task_id="gsm8k-1",
        task_type="math",
        success=False,
        score=0.0,
        predicted="6",
        reference="5",
        verifier_output={"match": False},
        failure_types=[],
    )

    failures = FailureDetector().detect(trace=trace, task_result=task_result)
    failure_types = {item.failure_type for item in failures}

    assert "F5_REASONING_OR_CODE_ERROR" in failure_types
    assert "F9_VERIFICATION_MISS" in failure_types


def test_failure_detector_covers_rule_based_failure_taxonomy() -> None:
    trace = ExecutionTrace(
        task_id="mbpp-1",
        graph_id="g2",
        node_outputs={
            "planner": make_output(
                "planner",
                "planner",
                {
                    "status": "success",
                    "task_summary": "write add function",
                    "subtasks": [
                        {
                            "id": "s1",
                            "description": "implement function",
                            "required_inputs": [],
                            "expected_output": "code",
                            "dependencies": [],
                        },
                        {
                            "id": "s2",
                            "description": "implement function",
                            "required_inputs": [],
                            "expected_output": "code",
                            "dependencies": [],
                        },
                    ],
                    "assumptions": [],
                    "risk_points": [],
                },
            ),
            "coder_1": make_output(
                "coder_1",
                "coder",
                {
                    "status": "success",
                    "code": "def add(a, b):\n return a +\n",
                    "reasoning_summary": "draft code",
                    "edge_cases_considered": [],
                    "confidence": 0.3,
                },
            ),
            "coder_2": make_output(
                "coder_2",
                "coder",
                {
                    "status": "success",
                    "code": "def add(a, b):\n    return a + b\n",
                    "reasoning_summary": "working code",
                    "edge_cases_considered": ["negative numbers"],
                    "confidence": 0.8,
                },
            ),
            "critic": make_output(
                "critic",
                "critic",
                {
                    "status": "success",
                    "target_node": "coder_1",
                    "verdict": "fail",
                    "failure_types": ["code_parse_error"],
                    "reason": "invalid syntax",
                    "repair_suggestion": "fix return expression",
                    "final_answer": "should not exist",
                },
            ),
            "aggregator": make_output(
                "aggregator",
                "aggregator",
                {
                    "status": "success",
                    "final_answer": "",
                    "final_code": "def add(a, b):\n return a +\n",
                    "used_subtasks": ["s1"],
                    "conflicts_found": [],
                    "confidence": 0.2,
                },
            ),
            "verifier": make_output(
                "verifier",
                "verifier",
                {
                    "status": "success",
                    "verdict": "pass",
                    "checked_items": ["tests"],
                    "detected_errors": [],
                    "can_accept": True,
                    "final_code": "def add(a, b):\n    return a + b\n",
                },
            ),
            "broken": make_output(
                "broken",
                "solver",
                {"status": "failed", "error_message": "json broken"},
                status="failed",
                raw_text="not-json",
            ),
        },
        edge_messages=[
            {"source": "planner", "target": "coder_1", "message": {"subtasks": [{"id": "s1"}, {"id": "s2"}]}, "status": "success"},
            {"source": "planner", "target": "coder_2", "message": {"subtasks": [{"id": "s1"}, {"id": "s2"}]}, "status": "success"},
            {"source": "coder_1", "target": "aggregator", "message": {"code": "def add(a, b):\n return a +\n"}, "status": "success"},
            {"source": "coder_2", "target": "aggregator", "message": {"code": "def add(a, b):\n    return a + b\n"}, "status": "success"},
            {"source": "aggregator", "target": "verifier", "message": {"final_code": "def add(a, b):\n return a +\n"}, "status": "success"},
        ],
        final_output={"status": "success", "final_code": "def add(a, b):\n return a +\n"},
        failures=[],
        metrics={
            "task_type": "code",
            "total_tokens": 1200,
            "llm_calls": 6,
            "budget": {"max_tokens": 100, "max_llm_calls": 3},
            "total_latency_ms": 2.0,
        },
    )
    task_result = TaskExecutionResult(
        task_id="mbpp-1",
        task_type="code",
        success=False,
        score=0.0,
        predicted="def add(a, b):\n return a +\n",
        reference=["assert add(2, 3) == 5"],
        verifier_output={"passed": False, "error": "code_exec_error: invalid syntax"},
        failure_types=[],
    )

    failures = FailureDetector().detect(trace=trace, task_result=task_result)
    failure_types = {item.failure_type for item in failures}

    assert "F1_FORMAT_ERROR" in failure_types
    assert "F2_TASK_DECOMPOSITION_MISSING" in failure_types
    assert "F3_TASK_DECOMPOSITION_REDUNDANT" in failure_types
    assert "F4_EXECUTION_ERROR" in failure_types
    assert "F5_REASONING_OR_CODE_ERROR" in failure_types
    assert "F6_ROLE_DEVIATION" in failure_types
    assert "F7_INTER_AGENT_CONFLICT" in failure_types
    assert "F8_INFORMATION_LOSS" in failure_types
    assert "F9_VERIFICATION_MISS" in failure_types
    assert "F10_COST_OVER_BUDGET" in failure_types


def test_failure_detector_allows_coercible_schema_variants_without_f1() -> None:
    trace = ExecutionTrace(
        task_id="gsm8k-2",
        graph_id="g3",
        node_outputs={
            "planner": make_output(
                "planner",
                "planner",
                {
                    "status": "success",
                    "task_summary": "plan steps",
                    "subtasks": ["identify numbers", "sum values"],
                    "assumptions": "standard arithmetic",
                    "risk_points": "calculation error",
                },
                raw_text=json.dumps(
                    {
                        "task_summary": "plan steps",
                        "subtasks": ["identify numbers", "sum values"],
                        "assumptions": "standard arithmetic",
                        "risk_points": "calculation error",
                    }
                ),
            ),
            "solver": make_output(
                "solver",
                "solver",
                {
                    "status": "success",
                    "subtask_id": 1,
                    "answer": 5,
                    "reasoning_summary": "2+3=5",
                    "used_inputs": {"a": 2, "b": 3},
                    "confidence": 1.0,
                },
                raw_text=json.dumps(
                    {
                        "subtask_id": 1,
                        "answer": 5,
                        "reasoning_summary": "2+3=5",
                        "used_inputs": {"a": 2, "b": 3},
                        "confidence": 1.0,
                    }
                ),
            ),
            "critic": make_output(
                "critic",
                "critic",
                {
                    "status": "success",
                    "target_node": 1,
                    "verdict": False,
                    "failure_types": "reasoning_issue",
                    "reason": ["bad logic"],
                    "repair_suggestion": None,
                },
                raw_text=json.dumps(
                    {
                        "target_node": 1,
                        "verdict": False,
                        "failure_types": "reasoning_issue",
                        "reason": ["bad logic"],
                        "repair_suggestion": None,
                    }
                ),
            ),
            "aggregator": make_output(
                "aggregator",
                "aggregator",
                {
                    "status": "success",
                    "final_answer": 5,
                    "final_code": "",
                    "used_subtasks": "task_1",
                    "conflicts_found": False,
                    "confidence": 1.0,
                },
                raw_text=json.dumps(
                    {
                        "final_answer": 5,
                        "final_code": "",
                        "used_subtasks": "task_1",
                        "conflicts_found": False,
                        "confidence": 1.0,
                    }
                ),
            ),
            "verifier": make_output(
                "verifier",
                "verifier",
                {
                    "status": "success",
                    "verdict": True,
                    "checked_items": "answer",
                    "detected_errors": None,
                    "can_accept": "yes",
                },
                raw_text=json.dumps(
                    {
                        "verdict": True,
                        "checked_items": "answer",
                        "detected_errors": None,
                        "can_accept": "yes",
                    }
                ),
            ),
            "refiner": make_output(
                "refiner",
                "refiner",
                {
                    "status": "success",
                    "refined_answer": 5,
                    "refined_code": ["def add(a, b):", "    return a + b"],
                    "changes": {"fix": "normalized"},
                    "confidence": 1.0,
                },
                raw_text=json.dumps(
                    {
                        "refined_answer": 5,
                        "refined_code": ["def add(a, b):", "    return a + b"],
                        "changes": {"fix": "normalized"},
                        "confidence": 1.0,
                    }
                ),
            ),
        },
        edge_messages=[],
        final_output={"status": "success", "final_answer": "5"},
        failures=[],
        metrics={"task_type": "math", "total_tokens": 100, "total_latency_ms": 1.0},
    )

    failures = FailureDetector().detect(trace=trace, task_result=None)
    failure_types = {item.failure_type for item in failures}

    assert "F1_FORMAT_ERROR" not in failure_types
