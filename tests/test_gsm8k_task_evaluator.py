from famas.core.schemas import AgentOutput, ExecutionTrace, TaskExample
from famas.evaluation.gsm8k_task_evaluator import GSM8KTaskEvaluator, extract_final_number


def test_extract_final_number_supports_integer_decimal_and_negative() -> None:
    assert extract_final_number("The answer is 42") == "42"
    assert extract_final_number("After solving, we get -3.5 as the final result.") == "-3.5"
    assert extract_final_number("numbers 1 then 2 then 2.75") == "2.75"
    assert extract_final_number("no numeric answer here") is None


def test_gsm8k_task_evaluator_compares_last_number_from_final_answer() -> None:
    task = TaskExample(
        task_id="gsm8k-1",
        task_type="math",
        prompt="A sample math problem",
        answer="42",
        tests=None,
        metadata={},
    )
    trace = ExecutionTrace(
        task_id="gsm8k-1",
        graph_id="g1",
        node_outputs={
            "aggregator": AgentOutput(
                agent_id="aggregator",
                role="aggregator",
                status="success",
                content={"final_answer": "We compute several values, and the final answer is 42."},
                raw_text="{}",
                confidence=0.9,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                error_message=None,
            )
        },
        edge_messages=[],
        final_output={"final_answer": "We compute several values, and the final answer is 42."},
        failures=[],
        metrics={"task_type": "math", "total_tokens": 0, "total_latency_ms": 0.0},
    )

    result = GSM8KTaskEvaluator().evaluate(task, trace)

    assert result.success is True
    assert result.score == 1.0
    assert result.verifier_output["exact_match"] is True
    assert result.verifier_output["predicted_answer"] == "42"
    assert result.verifier_output["gold_answer"] == "42"
    assert result.verifier_output["is_correct"] is True
