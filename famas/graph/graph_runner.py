from __future__ import annotations

from typing import Any

from famas.agents.base_agent import BaseAgent
from famas.core.schemas import AgentGraph, ExecutionTrace, FailureRecord
from famas.tasks.base_task import BaseTask


class GraphRunner:
    def __init__(
        self,
        agent_registry: dict[str, BaseAgent],
        max_parallel_branches: int = 1,
        max_scheduler_iterations: int = 10_000,
        verbose: bool = False,
    ) -> None:
        self.agent_registry = agent_registry
        self.max_parallel_branches = max_parallel_branches
        self.max_scheduler_iterations = max_scheduler_iterations
        self.verbose = verbose

    def run(
        self,
        *,
        task: BaseTask,
        graph: AgentGraph,
        global_context: dict[str, Any] | None = None,
    ) -> ExecutionTrace:
        node_outputs = {}
        execution_order: list[str] = []
        edge_messages: list[dict[str, Any]] = []
        failures: list[FailureRecord] = []
        visited: set[str] = set()
        ready_queue = [graph.entry_node]
        scheduler_iterations = 0
        global_context = global_context or {}

        while ready_queue:
            scheduler_iterations += 1
            if scheduler_iterations > self.max_scheduler_iterations:
                raise RuntimeError(
                    f"Graph execution exceeded scheduler limit for graph={graph.graph_id}. Possible cycle or unsatisfied dependency."
                )

            node_id = ready_queue.pop(0)
            if node_id in visited:
                continue

            predecessors = graph.predecessors(node_id)
            if any(parent not in node_outputs for parent in predecessors):
                ready_queue.append(node_id)
                continue

            node = graph.nodes[node_id]
            agent = self._resolve_agent(node_id=node_id, role=node.role)
            direct_upstream_outputs = [node_outputs[parent].content for parent in predecessors]
            visible_history_outputs = [node_outputs[seen_node].content for seen_node in execution_order]
            context = {
                "task_prompt": task.prompt,
                "upstream_outputs": visible_history_outputs,
                "direct_upstream_outputs": direct_upstream_outputs,
                "global_context": global_context,
                "node_id": node_id,
                "graph_id": graph.graph_id,
            }

            if self.verbose:
                print(
                    f"Executing node={node_id} role={node.role} "
                    f"predecessors={predecessors} upstream_count={len(visible_history_outputs)}"
                )

            result = agent.run(task, context)
            node_outputs[node_id] = result
            execution_order.append(node_id)
            visited.add(node_id)

            if result.status == "failed":
                failure = FailureRecord(
                    failure_id=f"{task.task_id}:{graph.graph_id}:{node_id}:{len(failures) + 1}",
                    node_id=node_id,
                    edge=None,
                    failure_type=self._infer_failure_type(result.content),
                    severity="high",
                    description=result.error_message or result.content.get("error_message") or "Agent execution failed.",
                    evidence={
                        "agent_id": result.agent_id,
                        "role": result.role,
                        "content": result.content,
                    },
                )
                failures.append(failure)
                if self.verbose:
                    print(f"Node failed node={node_id} role={node.role} error={failure.description}")

            for successor in graph.successors(node_id):
                edge_messages.append(
                    {
                        "source": node_id,
                        "target": successor,
                        "message": result.content,
                        "status": result.status,
                    }
                )
                if successor not in ready_queue and successor not in visited:
                    ready_queue.append(successor)

        final_output = (
            node_outputs[graph.exit_node].content
            if graph.exit_node in node_outputs
            else {"status": "failed", "error": "no_terminal_output"}
        )
        total_tokens = sum(output.total_tokens for output in node_outputs.values())
        total_latency_ms = sum(output.content.get("latency_ms", 0.0) for output in node_outputs.values())
        trace = ExecutionTrace(
            task_id=task.task_id,
            graph_id=graph.graph_id,
            node_outputs=node_outputs,
            edge_messages=edge_messages,
            final_output=final_output,
            failures=failures,
            metrics={
                "task_type": task.task_type,
                "total_tokens": total_tokens,
                "total_latency_ms": total_latency_ms,
                "max_parallel_branches": self.max_parallel_branches,
                "execution_order": execution_order,
                "failed_nodes": [failure.node_id for failure in failures if failure.node_id],
                "global_context": global_context,
            },
        )
        if self.verbose:
            print(
                f"Completed graph={graph.graph_id} task={task.task_id} "
                f"nodes={len(node_outputs)} failures={len(failures)}"
            )
        return trace

    def _resolve_agent(self, *, node_id: str, role: str) -> BaseAgent:
        if node_id in self.agent_registry:
            return self.agent_registry[node_id]
        if role in self.agent_registry:
            return self.agent_registry[role]
        raise KeyError(f"No agent registered for node_id={node_id!r} or role={role!r}")

    def _infer_failure_type(self, payload: dict[str, Any]) -> str:
        failure_types = payload.get("failure_types", [])
        if failure_types:
            return str(failure_types[0])
        return "agent_execution_failed"
