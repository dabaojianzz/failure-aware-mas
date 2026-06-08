from __future__ import annotations

import re

from famas.core.schemas import ExecutionTrace, TaskExample
from famas.evaluation.metrics import TaskExecutionResult


NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def extract_final_number(text: str) -> str | None:
    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return matches[-1]


class GSM8KTaskEvaluator:
    def evaluate(self, task: TaskExample, trace: ExecutionTrace) -> TaskExecutionResult:
        final_answer = (
            trace.final_output.get("final_answer")
            or trace.final_output.get("answer")
            or self._find_recent_answer(trace)
            or ""
        )
        predicted_answer = extract_final_number(str(final_answer))
        gold_answer = extract_final_number(str(task.answer or ""))
        exact_match = predicted_answer is not None and gold_answer is not None and predicted_answer == gold_answer
        verifier_output = {
            "exact_match": exact_match,
            "predicted_answer": predicted_answer or "",
            "gold_answer": gold_answer or "",
            "is_correct": exact_match,
        }
        return TaskExecutionResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=exact_match,
            score=1.0 if exact_match else 0.0,
            predicted=predicted_answer or "",
            reference=gold_answer or "",
            verifier_output=verifier_output,
            failure_types=[],
            total_tokens=trace.metrics.get("total_tokens", 0),
            total_latency_ms=trace.metrics.get("total_latency_ms", 0.0),
        )

    def _find_recent_answer(self, trace: ExecutionTrace) -> str | None:
        for output in reversed(list(trace.node_outputs.values())):
            if output.content.get("final_answer"):
                return str(output.content["final_answer"])
            if output.content.get("answer"):
                return str(output.content["answer"])
        return None
