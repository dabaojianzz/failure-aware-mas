from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from famas.evaluation.metrics import BatchMetrics
from famas.graph.agent_graph import AgentGraph
from famas.graph.graph_mutation import generate_mutations, mutate_graph
from famas.search.objective import Objective


@dataclass
class SearchCandidate:
    graph: AgentGraph
    metrics: BatchMetrics
    objective_score: float
    history: list[str] = field(default_factory=list)


class BeamSearch:
    def __init__(
        self,
        *,
        objective: Objective,
        beam_width: int = 2,
        mutation_operators: list[str] | None = None,
    ) -> None:
        self.objective = objective
        self.beam_width = beam_width
        self.mutation_operators = mutation_operators or ["add_critic", "add_refiner", "bypass_critic"]

    def search(
        self,
        *,
        initial_graph: AgentGraph,
        evaluator: Callable[[AgentGraph], BatchMetrics],
        max_iterations: int = 2,
    ) -> list[SearchCandidate]:
        initial_metrics = evaluator(initial_graph)
        beam = [
            SearchCandidate(
                graph=initial_graph,
                metrics=initial_metrics,
                objective_score=self.objective.score(initial_metrics),
                history=[initial_graph.graph_id],
            )
        ]

        for _ in range(max_iterations):
            expanded: list[SearchCandidate] = []
            for candidate in beam:
                expanded.append(candidate)
                for operator in self.mutation_operators:
                    mutated = mutate_graph(candidate.graph, operator)
                    metrics = evaluator(mutated)
                    expanded.append(
                        SearchCandidate(
                            graph=mutated,
                            metrics=metrics,
                            objective_score=self.objective.score(metrics),
                            history=candidate.history + [mutated.graph_id],
                        )
                    )
            expanded.sort(key=lambda item: item.objective_score, reverse=True)
            beam = expanded[: self.beam_width]
        return beam


@dataclass
class FailureAwareGraphScore:
    graph: AgentGraph
    avg_score: float
    avg_cost: float
    avg_failure: float
    objective: float
    failure_stats: dict[str, int] = field(default_factory=dict)
    task_results: list[Any] = field(default_factory=list)


@dataclass
class FailureAwareBeamSearchResult:
    best_graph: AgentGraph
    search_history: list[dict[str, Any]]


class FailureAwareBeamSearch:
    def __init__(
        self,
        *,
        beam_size: int,
        max_rounds: int,
        lambda_cost: float,
        mu_failure: float,
        max_nodes: int = 16,
        max_edges: int = 32,
    ) -> None:
        self.beam_size = beam_size
        self.max_rounds = max_rounds
        self.lambda_cost = lambda_cost
        self.mu_failure = mu_failure
        self.max_nodes = max_nodes
        self.max_edges = max_edges

    def search(
        self,
        *,
        initial_graphs: list[AgentGraph],
        search_tasks: list[Any],
        evaluator: Any,
        graph_runner: Any,
        failure_detector: Any,
    ) -> FailureAwareBeamSearchResult:
        beam = self._dedupe_graphs(initial_graphs)
        history: list[dict[str, Any]] = []
        best_score: FailureAwareGraphScore | None = None

        for round_index in range(1, self.max_rounds + 1):
            current_scores = [
                self._evaluate_graph(
                    graph=graph,
                    search_tasks=search_tasks,
                    evaluator=evaluator,
                    graph_runner=graph_runner,
                    failure_detector=failure_detector,
                )
                for graph in beam
            ]

            mutated_graphs: list[AgentGraph] = []
            for score in current_scores:
                mutated_graphs.extend(
                    generate_mutations(
                        score.graph,
                        score.failure_stats,
                        max_nodes=self.max_nodes,
                        max_edges=self.max_edges,
                    )
                )

            candidate_graphs = self._dedupe_graphs([score.graph for score in current_scores] + mutated_graphs)
            candidate_scores = [
                self._evaluate_graph(
                    graph=graph,
                    search_tasks=search_tasks,
                    evaluator=evaluator,
                    graph_runner=graph_runner,
                    failure_detector=failure_detector,
                )
                for graph in candidate_graphs
            ]
            candidate_scores.sort(key=lambda item: item.objective, reverse=True)
            selected_scores = candidate_scores[: self.beam_size]
            beam = [item.graph for item in selected_scores]

            if selected_scores:
                if best_score is None or selected_scores[0].objective > best_score.objective:
                    best_score = selected_scores[0]

            history.append(
                {
                    "round": round_index,
                    "evaluated_graphs": [
                        {
                            "graph_id": score.graph.graph_id,
                            "avg_score": score.avg_score,
                            "avg_cost": score.avg_cost,
                            "avg_failure": score.avg_failure,
                            "objective": score.objective,
                            "failure_stats": score.failure_stats,
                        }
                        for score in candidate_scores
                    ],
                    "selected_graph_ids": [score.graph.graph_id for score in selected_scores],
                }
            )

        if best_score is None:
            raise ValueError("FailureAwareBeamSearch requires at least one initial graph.")
        return FailureAwareBeamSearchResult(best_graph=best_score.graph, search_history=history)

    def _evaluate_graph(
        self,
        *,
        graph: AgentGraph,
        search_tasks: list[Any],
        evaluator: Any,
        graph_runner: Any,
        failure_detector: Any,
    ) -> FailureAwareGraphScore:
        task_results = []
        total_score = 0.0
        total_cost = 0.0
        total_failure = 0.0
        failure_stats: dict[str, int] = {}

        for task in search_tasks:
            trace = graph_runner.run(task=task, graph=graph)
            result = evaluator.evaluate(task, trace) if hasattr(evaluator, "evaluate") else evaluator(task, trace)
            failures = (
                failure_detector.detect(trace=trace, task_result=result)
                if hasattr(failure_detector, "detect")
                else failure_detector(trace=trace, task_result=result)
            )
            for failure in failures:
                failure_stats[failure.failure_type] = failure_stats.get(failure.failure_type, 0) + 1
            task_results.append({"task_result": result, "trace": trace, "failures": failures})
            total_score += float(result.score)
            total_cost += float(getattr(result, "total_tokens", 0))
            total_failure += float(len(failures))

        task_count = max(1, len(search_tasks))
        avg_score = total_score / task_count
        avg_cost = total_cost / task_count
        avg_failure = total_failure / task_count
        objective = avg_score - self.lambda_cost * avg_cost - self.mu_failure * avg_failure
        return FailureAwareGraphScore(
            graph=graph,
            avg_score=avg_score,
            avg_cost=avg_cost,
            avg_failure=avg_failure,
            objective=objective,
            failure_stats=failure_stats,
            task_results=task_results,
        )

    def _dedupe_graphs(self, graphs: list[AgentGraph]) -> list[AgentGraph]:
        unique: list[AgentGraph] = []
        seen = set()
        for graph in graphs:
            signature = (
                tuple(sorted((node_id, node.role) for node_id, node in graph.nodes.items())),
                tuple(graph.edges),
                graph.entry_node,
                graph.exit_node,
            )
            if signature in seen:
                continue
            seen.add(signature)
            unique.append(graph)
        return unique
