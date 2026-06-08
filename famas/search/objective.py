from __future__ import annotations

from dataclasses import dataclass

from famas.evaluation.metrics import BatchMetrics


@dataclass
class Objective:
    accuracy_weight: float = 1.0
    failure_penalty: float = 0.5
    token_cost_penalty: float = 0.001
    latency_penalty: float = 0.0001

    def score(self, metrics: BatchMetrics) -> float:
        return (
            self.accuracy_weight * metrics.success_rate
            - self.failure_penalty * metrics.failure_rate
            - self.token_cost_penalty * metrics.average_tokens
            - self.latency_penalty * metrics.average_latency_ms
        )

