from __future__ import annotations

from famas.core.schemas import ExecutionTrace, TaskExample
from famas.evaluation.code_runner import CodeRunner
from famas.evaluation.metrics import TaskExecutionResult


class MBPPTaskEvaluator:
    def __init__(self, code_runner: CodeRunner | None = None) -> None:
        self.code_runner = code_runner or CodeRunner(timeout_seconds=5)

    def evaluate(self, task: TaskExample, trace: ExecutionTrace) -> TaskExecutionResult:
        code = (
            trace.final_output.get("final_code")
            or trace.final_output.get("code")
            or self._find_recent_code(trace)
            or ""
        )
        result = self.code_runner.run(code, task.tests or [])
        return TaskExecutionResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=result.passed,
            score=result.pass_rate,
            predicted=code,
            reference=task.tests or [],
            verifier_output=result.to_dict(),
            failure_types=[],
            total_tokens=trace.metrics.get("total_tokens", 0),
            total_latency_ms=trace.metrics.get("total_latency_ms", 0.0),
        )

    def _find_recent_code(self, trace: ExecutionTrace) -> str | None:
        for output in reversed(list(trace.node_outputs.values())):
            if output.content.get("final_code"):
                return str(output.content["final_code"])
            if output.content.get("code"):
                return str(output.content["code"])
        return None
