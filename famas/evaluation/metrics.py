from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TaskExecutionResult:
    task_id: str
    task_type: str
    success: bool
    score: float
    predicted: Any
    reference: Any
    verifier_output: dict[str, Any]
    failure_types: list[str]
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchMetrics:
    total_tasks: int
    success_rate: float
    average_score: float
    average_tokens: float
    average_latency_ms: float
    failure_rate: float
    failure_type_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_task_results(results: list[TaskExecutionResult]) -> BatchMetrics:
    total = len(results)
    if total == 0:
        return BatchMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, {})

    success_count = sum(1 for item in results if item.success)
    average_score = sum(item.score for item in results) / total
    average_tokens = sum(item.total_tokens for item in results) / total
    average_latency_ms = sum(item.total_latency_ms for item in results) / total

    failure_counts: dict[str, int] = {}
    total_failure_events = 0
    for item in results:
        for failure in item.failure_types:
            failure_counts[failure] = failure_counts.get(failure, 0) + 1
            total_failure_events += 1

    return BatchMetrics(
        total_tasks=total,
        success_rate=success_count / total,
        average_score=average_score,
        average_tokens=average_tokens,
        average_latency_ms=average_latency_ms,
        failure_rate=(total - success_count) / total,
        failure_type_counts=failure_counts,
    )
