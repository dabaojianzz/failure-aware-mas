from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from famas.evaluation.failure_detector import FailureDetector
from famas.evaluation.gsm8k_task_evaluator import GSM8KTaskEvaluator
from famas.evaluation.mbpp_task_evaluator import MBPPTaskEvaluator
from famas.evaluation.metrics import TaskExecutionResult
from famas.graph.graph_runner import GraphRunner
from famas.graph.graph_templates import build_graph_from_template
from famas.llm import build_llm_client
from famas.search import FailureAwareBeamSearch
from famas.search.beam_search import BeamSearch
from famas.search.objective import Objective
from famas.utils import append_run_manifest, dump_json, load_jsonl, load_project_config, set_random_seed
from experiments.run_single_task import build_agent_registry, build_task


@dataclass
class BaselineRunResult:
    method: str
    graph_id: str
    metric_row: dict[str, Any]
    traces: list[dict[str, Any]]
    task_results: list[TaskExecutionResult]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--beam-size", type=int, default=2)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--lambda-cost", type=float, default=0.001)
    parser.add_argument("--mu-failure", type=float, default=0.1)
    parser.add_argument("--random-seed", type=int, default=None)
    args = parser.parse_args()

    config = load_project_config(PROJECT_ROOT / args.config)
    run_baselines(
        config=config,
        beam_size=args.beam_size,
        max_rounds=args.max_rounds,
        lambda_cost=args.lambda_cost,
        mu_failure=args.mu_failure,
        random_seed=args.random_seed,
    )


def run_baselines(
    *,
    config: Any,
    beam_size: int = 2,
    max_rounds: int = 2,
    lambda_cost: float = 0.001,
    mu_failure: float = 0.1,
    random_seed: int = 0,
) -> list[BaselineRunResult]:
    seed = random_seed if random_seed is not None else config.experiment.random_seed
    set_random_seed(seed)
    task_type = config.task_type
    samples = load_jsonl(PROJECT_ROOT / config.dataset_path)[: config.max_samples]
    tasks = [build_task(sample, task_type) for sample in samples]
    output_dir = PROJECT_ROOT / config.experiment.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    client = build_llm_client(config.llm)
    registry = build_agent_registry(client)
    graph_runner = GraphRunner(registry, verbose=config.experiment.verbose)
    evaluator = GSM8KTaskEvaluator() if task_type == "math" else MBPPTaskEvaluator()
    failure_detector = FailureDetector()
    objective = Objective(
        accuracy_weight=1.0,
        failure_penalty=mu_failure,
        token_cost_penalty=lambda_cost,
        latency_penalty=0.0,
    )
    import random

    rng = random.Random(seed)

    baseline_graphs = resolve_baseline_graphs(task_type)
    methods = [
        "single_agent",
        "fixed_chain",
        "critic_refiner",
        "parallel_solver",
        "random_graph_search",
        "score_only_beam_search",
        "failure_aware_beam_search",
    ]

    results: list[BaselineRunResult] = []
    for method in methods:
        if method in baseline_graphs:
            selected_graph = baseline_graphs[method][0]
        elif method == "random_graph_search":
            selected_graph = _run_random_graph_search(
                initial_graphs=_flatten_graphs(baseline_graphs),
                tasks=tasks,
                evaluator=evaluator,
                graph_runner=graph_runner,
                failure_detector=failure_detector,
                objective=objective,
                max_rounds=max_rounds,
                rng=rng,
            )
        elif method == "score_only_beam_search":
            selected_graph = _run_score_only_beam_search(
                initial_graphs=_flatten_graphs(baseline_graphs),
                tasks=tasks,
                evaluator=evaluator,
                graph_runner=graph_runner,
                failure_detector=failure_detector,
                objective=objective,
                beam_size=beam_size,
                max_rounds=max_rounds,
            )
        elif method == "failure_aware_beam_search":
            selected_graph = FailureAwareBeamSearch(
                beam_size=beam_size,
                max_rounds=max_rounds,
                lambda_cost=lambda_cost,
                mu_failure=mu_failure,
            ).search(
                initial_graphs=_flatten_graphs(baseline_graphs),
                search_tasks=tasks,
                evaluator=evaluator,
                graph_runner=graph_runner,
                failure_detector=failure_detector,
            ).best_graph
        else:
            raise ValueError(f"Unsupported baseline method: {method}")

        result = _evaluate_method(
            method=method,
            graph=selected_graph,
            tasks=tasks,
            evaluator=evaluator,
            graph_runner=graph_runner,
            failure_detector=failure_detector,
            lambda_cost=lambda_cost,
            mu_failure=mu_failure,
            output_dir=output_dir,
        )
        results.append(result)

    results_csv_path = output_dir / f"results_{task_type}.csv"
    _write_results_csv(results_csv_path, results)
    best_result = max(results, key=lambda item: float(item.metric_row["cost_adjusted_score"]), default=None)
    append_run_manifest(
        output_dir=output_dir,
        run_type="baselines",
        task_type=task_type,
        task_name=config.task_name,
        seed=seed,
        config=config.to_dict(),
        artifacts={
            "results_csv": results_csv_path,
            "traces_dir": output_dir / "traces",
        },
        summary={
            "num_tasks": len(tasks),
            "methods": [result.method for result in results],
            "num_methods": len(results),
            "best_method": best_result.method if best_result else None,
            "best_graph_id": best_result.graph_id if best_result else None,
            "best_cost_adjusted_score": best_result.metric_row["cost_adjusted_score"] if best_result else None,
        },
    )
    return results


def resolve_baseline_graphs(task_type: str) -> dict[str, list[Any]]:
    if task_type == "math":
        return {
            "single_agent": [build_graph_from_template("single_agent_math", {})],
            "fixed_chain": [build_graph_from_template("fixed_chain_math", {})],
            "critic_refiner": [build_graph_from_template("critic_refiner_math", {})],
            "parallel_solver": [build_graph_from_template("parallel_solver_math", {})],
        }
    return {
        "single_agent": [build_graph_from_template("single_agent_code", {})],
        "fixed_chain": [build_graph_from_template("fixed_chain_code", {})],
        "critic_refiner": [build_graph_from_template("critic_refiner_code", {})],
        "parallel_solver": [build_graph_from_template("parallel_coder_code", {})],
    }


def _flatten_graphs(graph_map: dict[str, list[Any]]) -> list[Any]:
    flattened = []
    for graphs in graph_map.values():
        flattened.extend(graphs)
    return flattened


def _run_random_graph_search(
    *,
    initial_graphs: list[Any],
    tasks: list[Any],
    evaluator: Any,
    graph_runner: GraphRunner,
    failure_detector: FailureDetector,
    objective: Objective,
    max_rounds: int,
    rng: random.Random,
):
    best_graph = initial_graphs[0]
    best_objective = float("-inf")
    pool = list(initial_graphs)
    from famas.graph.graph_mutation import generate_mutations

    for _ in range(max_rounds):
        graph = rng.choice(pool)
        score = _score_graph(graph, tasks, evaluator, graph_runner, failure_detector, objective)
        if score > best_objective:
            best_objective = score
            best_graph = graph
        failure_stats = _collect_failure_stats(graph, tasks, evaluator, graph_runner, failure_detector)
        pool.extend(generate_mutations(graph, failure_stats))
    return best_graph


def _run_score_only_beam_search(
    *,
    initial_graphs: list[Any],
    tasks: list[Any],
    evaluator: Any,
    graph_runner: GraphRunner,
    failure_detector: FailureDetector,
    objective: Objective,
    beam_size: int,
    max_rounds: int,
):
    base_graph = initial_graphs[0]

    def aggregate_metrics(graph):
        task_results = []
        for task in tasks:
            trace = graph_runner.run(task=task, graph=graph)
            result = evaluator.evaluate(task, trace)
            task_results.append(result)
        from famas.evaluation.metrics import aggregate_task_results

        return aggregate_task_results(task_results)

    beam = BeamSearch(
        objective=objective,
        beam_width=beam_size,
        mutation_operators=[
            "add_critic_after_solver",
            "add_verifier_before_aggregator",
            "add_refiner_after_critic",
            "add_parallel_solver_or_coder",
            "simplify_graph",
        ],
    ).search(
        initial_graph=base_graph,
        evaluator=aggregate_metrics,
        max_iterations=max_rounds,
    )
    return beam[0].graph


def _evaluate_method(
    *,
    method: str,
    graph: Any,
    tasks: list[Any],
    evaluator: Any,
    graph_runner: GraphRunner,
    failure_detector: FailureDetector,
    lambda_cost: float,
    mu_failure: float,
    output_dir: Path,
) -> BaselineRunResult:
    task_type = tasks[0].task_type if tasks else "unknown"
    traces_output_dir = output_dir / "traces" / method
    traces_output_dir.mkdir(parents=True, exist_ok=True)
    traces: list[dict[str, Any]] = []
    task_results: list[TaskExecutionResult] = []
    total_conflicts = 0
    total_verification_miss = 0
    total_node_failures = 0
    total_runtime = 0.0
    total_tokens = 0.0
    total_llm_calls = 0.0

    for task in tasks:
        trace = graph_runner.run(task=task, graph=graph)
        result = evaluator.evaluate(task, trace)
        failures = failure_detector.detect(trace=trace, task_result=result)
        result.failure_types = [failure.failure_type for failure in failures]
        task_results.append(result)
        traces.append(trace.to_dict())
        dump_json(traces_output_dir / f"{task.task_id}.json", trace)

        total_node_failures += len(trace.failures)
        total_conflicts += sum(1 for failure in failures if failure.failure_type == "F7_INTER_AGENT_CONFLICT")
        total_verification_miss += sum(1 for failure in failures if failure.failure_type == "F9_VERIFICATION_MISS")
        total_runtime += float(trace.metrics.get("total_latency_ms", 0.0))
        total_tokens += float(trace.metrics.get("total_tokens", 0.0))
        total_llm_calls += float(len(trace.node_outputs))

    task_count = max(1, len(tasks))
    accuracy_or_pass = sum(1.0 if result.success else 0.0 for result in task_results) / task_count
    avg_token_cost = total_tokens / task_count
    avg_llm_calls = total_llm_calls / task_count
    avg_node_failure_count = total_node_failures / task_count
    avg_conflict_count = total_conflicts / task_count
    avg_verification_miss_count = total_verification_miss / task_count
    avg_runtime = total_runtime / task_count
    cost_adjusted_score = accuracy_or_pass - lambda_cost * avg_token_cost - mu_failure * avg_node_failure_count

    metric_row = {
        "method": method,
        "graph_id": graph.graph_id,
        "accuracy": accuracy_or_pass if task_type == "math" else "",
        "pass_rate": accuracy_or_pass if task_type == "code" else "",
        "avg_token_cost": avg_token_cost,
        "avg_llm_calls": avg_llm_calls,
        "avg_node_failure_count": avg_node_failure_count,
        "avg_conflict_count": avg_conflict_count,
        "avg_verification_miss_count": avg_verification_miss_count,
        "avg_runtime": avg_runtime,
        "cost_adjusted_score": cost_adjusted_score,
    }
    return BaselineRunResult(
        method=method,
        graph_id=graph.graph_id,
        metric_row=metric_row,
        traces=traces,
        task_results=task_results,
    )


def _score_graph(
    graph: Any,
    tasks: list[Any],
    evaluator: Any,
    graph_runner: GraphRunner,
    failure_detector: FailureDetector,
    objective: Objective,
) -> float:
    from famas.evaluation.metrics import aggregate_task_results

    task_results = []
    for task in tasks:
        trace = graph_runner.run(task=task, graph=graph)
        result = evaluator.evaluate(task, trace)
        failures = failure_detector.detect(trace=trace, task_result=result)
        result.failure_types = [failure.failure_type for failure in failures]
        task_results.append(result)
    return objective.score(aggregate_task_results(task_results))


def _collect_failure_stats(
    graph: Any,
    tasks: list[Any],
    evaluator: Any,
    graph_runner: GraphRunner,
    failure_detector: FailureDetector,
) -> dict[str, int]:
    stats: dict[str, int] = {}
    for task in tasks:
        trace = graph_runner.run(task=task, graph=graph)
        result = evaluator.evaluate(task, trace)
        failures = failure_detector.detect(trace=trace, task_result=result)
        for failure in failures:
            stats[failure.failure_type] = stats.get(failure.failure_type, 0) + 1
    return stats


def _write_results_csv(path: Path, results: list[BaselineRunResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "graph_id",
        "accuracy",
        "pass_rate",
        "avg_token_cost",
        "avg_llm_calls",
        "avg_node_failure_count",
        "avg_conflict_count",
        "avg_verification_miss_count",
        "avg_runtime",
        "cost_adjusted_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result.metric_row)


if __name__ == "__main__":
    main()
