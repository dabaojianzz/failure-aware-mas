from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from famas.evaluation.failure_detector import FailureDetector
from famas.evaluation.gsm8k_task_evaluator import GSM8KTaskEvaluator
from famas.graph.graph_runner import GraphRunner
from famas.graph.graph_templates import build_graph_from_template
from famas.llm import build_llm_client
from famas.search import FailureAwareBeamSearch
from famas.utils import append_run_manifest, dump_json, load_jsonl, load_project_config, load_search_overrides, set_random_seed
from experiments.run_single_task import build_agent_registry, build_task
from famas.evaluation.mbpp_task_evaluator import MBPPTaskEvaluator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--search-config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    root = PROJECT_ROOT
    task_config = load_project_config(root / args.task_config)
    search_config = load_search_overrides(root / args.search_config)
    seed = task_config.experiment.random_seed if args.seed is None else args.seed
    set_random_seed(seed)
    samples = load_jsonl(root / task_config.dataset_path)[: task_config.max_samples]

    client = build_llm_client(task_config.llm)
    registry = build_agent_registry(client)
    runner = GraphRunner(registry, max_parallel_branches=2, verbose=task_config.experiment.verbose)
    detector = FailureDetector()
    evaluator = GSM8KTaskEvaluator() if task_config.task_type == "math" else MBPPTaskEvaluator()

    initial_templates = task_config.metadata.get("baselines") or [
        "fixed_chain_math" if task_config.task_type == "math" else "fixed_chain_code"
    ]
    initial_graphs = [build_graph_from_template(template_name, registry) for template_name in initial_templates]
    search_task_limit = min(len(samples), task_config.experiment.num_search_tasks)
    search_tasks = [build_task(sample, task_config.task_type) for sample in samples[:search_task_limit]]

    result = FailureAwareBeamSearch(
        beam_size=search_config.beam_size,
        max_rounds=search_config.max_rounds,
        lambda_cost=search_config.lambda_cost,
        mu_failure=search_config.mu_failure,
        max_nodes=search_config.max_nodes,
        max_edges=search_config.max_edges,
    ).search(
        initial_graphs=initial_graphs,
        search_tasks=search_tasks,
        evaluator=evaluator,
        graph_runner=runner,
        failure_detector=detector,
    )

    output = {
        "config": task_config.to_dict(),
        "search": search_config.to_dict(),
        "seed": seed,
        "best_graph": result.best_graph,
        "search_history": result.search_history,
    }
    output_file = root / task_config.experiment.output_dir / f"search_{task_config.task_name}.json"
    dump_json(output_file, output)
    append_run_manifest(
        output_dir=root / task_config.experiment.output_dir,
        run_type="search",
        task_type=task_config.task_type,
        task_name=task_config.task_name,
        seed=seed,
        config={
            "task": task_config.to_dict(),
            "search": search_config.to_dict(),
        },
        artifacts={"search_result_json": output_file},
        summary={
            "num_search_tasks": len(search_tasks),
            "num_rounds": len(result.search_history),
            "best_graph_id": result.best_graph.graph_id,
            "selected_graph_ids_by_round": [
                round_record.get("selected_graph_ids", []) for round_record in result.search_history
            ],
        },
    )
    print(f"Saved search results to {output_file}")


if __name__ == "__main__":
    main()
