from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TaskExample:
    task_id: str
    task_type: str
    prompt: str
    answer: str | None = None
    tests: list[str] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentOutput:
    agent_id: str
    role: str
    status: str
    content: dict[str, Any]
    raw_text: str
    confidence: float | None = None
    token_usage: dict[str, int] = field(default_factory=dict)
    error_message: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.token_usage.get("total_tokens", 0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentNode:
    node_id: str
    role: str
    prompt_template: str
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentGraph:
    graph_id: str
    nodes: dict[str, AgentNode]
    edges: list[tuple[str, str]]
    entry_node: str
    exit_node: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "nodes": {node_id: node.to_dict() for node_id, node in sorted(self.nodes.items())},
            "edges": [[source, target] for source, target in self.edges],
            "entry_node": self.entry_node,
            "exit_node": self.exit_node,
        }

    def successors(self, node_id: str) -> list[str]:
        return [target for source, target in self.edges if source == node_id]

    def predecessors(self, node_id: str) -> list[str]:
        return [source for source, target in self.edges if target == node_id]


@dataclass
class FailureRecord:
    failure_id: str
    node_id: str | None
    edge: tuple[str, str] | None
    failure_type: str
    severity: str
    description: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_id": self.failure_id,
            "node_id": self.node_id,
            "edge": list(self.edge) if self.edge else None,
            "failure_type": self.failure_type,
            "severity": self.severity,
            "description": self.description,
            "evidence": self.evidence,
        }


@dataclass
class ExecutionTrace:
    task_id: str
    graph_id: str
    node_outputs: dict[str, AgentOutput]
    edge_messages: list[dict[str, Any]]
    final_output: dict[str, Any]
    failures: list[FailureRecord]
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "graph_id": self.graph_id,
            "node_outputs": {key: value.to_dict() for key, value in self.node_outputs.items()},
            "edge_messages": self.edge_messages,
            "final_output": self.final_output,
            "failures": [item.to_dict() for item in self.failures],
            "metrics": self.metrics,
        }
