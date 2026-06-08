from famas.core.schemas import AgentOutput, ExecutionTrace, TaskExample
from famas.evaluation.code_runner import CodeRunner
from famas.evaluation.mbpp_task_evaluator import MBPPTaskEvaluator


def test_code_runner_passes_valid_code() -> None:
    result = CodeRunner(timeout_seconds=5).run(
        "def add(a, b):\n    return a + b\n",
        ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
    )

    assert result.syntax_ok is True
    assert result.tests_passed == 2
    assert result.total_tests == 2
    assert result.pass_rate == 1.0
    assert result.error_message is None


def test_code_runner_reports_syntax_error() -> None:
    result = CodeRunner(timeout_seconds=5).run(
        "def add(a, b):\n    return a +\n",
        ["assert add(2, 3) == 5"],
    )

    assert result.syntax_ok is False
    assert result.tests_passed == 0
    assert result.pass_rate == 0.0
    assert result.error_message is not None


def test_code_runner_reports_timeout() -> None:
    result = CodeRunner(timeout_seconds=1).run(
        "def hang():\n    while True:\n        pass\n",
        ["hang()"],
    )

    assert result.syntax_ok is True
    assert result.tests_passed == 0
    assert result.pass_rate == 0.0
    assert "timeout" in (result.error_message or "").lower()


def test_mbpp_task_evaluator_uses_trace_final_code() -> None:
    task = TaskExample(
        task_id="mbpp-1",
        task_type="code",
        prompt="Write add.",
        answer=None,
        tests=["assert add(2, 3) == 5"],
        metadata={"entry_point": "add"},
    )
    trace = ExecutionTrace(
        task_id="mbpp-1",
        graph_id="g1",
        node_outputs={
            "aggregator": AgentOutput(
                agent_id="aggregator",
                role="aggregator",
                status="success",
                content={"final_code": "def add(a, b):\n    return a + b\n"},
                raw_text="{}",
                confidence=1.0,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                error_message=None,
            )
        },
        edge_messages=[],
        final_output={"final_code": "def add(a, b):\n    return a + b\n"},
        failures=[],
        metrics={"task_type": "code", "total_tokens": 0, "total_latency_ms": 0.0},
    )

    result = MBPPTaskEvaluator(CodeRunner(timeout_seconds=5)).evaluate(task, trace)

    assert result.success is True
    assert result.score == 1.0
    assert result.verifier_output["tests_passed"] == 1
