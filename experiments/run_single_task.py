from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from famas.agents import (
    AggregatorAgent,
    CoderAgent,
    CriticAgent,
    PlannerAgent,
    RefinerAgent,
    SolverAgent,
    VerifierAgent,
)
from famas.core.schemas import TaskExample
from famas.evaluation.code_runner import CodeRunner
from famas.evaluation.failure_detector import FailureDetector
from famas.evaluation.gsm8k_task_evaluator import GSM8KTaskEvaluator
from famas.evaluation.metrics import TaskExecutionResult
from famas.evaluation.mbpp_task_evaluator import MBPPTaskEvaluator
from famas.graph.graph_runner import GraphRunner
from famas.graph.graph_templates import build_graph_from_template
from famas.llm import BaseLLMClient, build_llm_client
from famas.utils import append_run_manifest, dump_json, load_jsonl, load_project_config, set_random_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    root = PROJECT_ROOT
    config = load_project_config(root / args.config)
    seed = config.experiment.random_seed if args.seed is None else args.seed
    set_random_seed(seed)
    samples = load_jsonl(root / config.dataset_path)
    client = build_llm_client(config.llm)
    registry = build_agent_registry(client)
    graph = build_graph_from_template(args.graph, registry)
    runner = GraphRunner(registry, verbose=config.experiment.verbose)
    detector = FailureDetector()

    sample = samples[0]
    task = build_task(sample, config.task_type)
    trace = runner.run(task=task, graph=graph)
    result = evaluate_task(task, trace)
    failure_report = detector.analyze(trace=trace, task_result=result)
    result.failure_types = [item.value for item in failure_report.failure_types]

    output = {
        "config": config.to_dict(),
        "seed": seed,
        "task": task.to_dict(),
        "graph": graph.to_dict(),
        "trace": trace,
        "result": result,
        "failure_report": {
            "failure_types": [item.value for item in failure_report.failure_types],
            "failure_counts": failure_report.failure_counts,
            "notes": failure_report.notes,
        },
    }
    output_path = root / config.experiment.output_dir / f"single_task_{task.task_id}_{graph.graph_id}.json"
    dump_json(output_path, output)
    append_run_manifest(
        output_dir=root / config.experiment.output_dir,
        run_type="single_task",
        task_type=task.task_type,
        task_name=config.task_name,
        seed=seed,
        config=config.to_dict(),
        artifacts={"result_json": output_path},
        summary={
            "task_id": task.task_id,
            "graph_id": graph.graph_id,
            "success": result.success,
            "score": result.score,
            "failure_types": result.failure_types,
        },
    )
    print(f"Saved output to {output_path}")


def build_agent_registry(client: BaseLLMClient) -> dict[str, object]:
    return {
        "planner": PlannerAgent("planner", client),
        "solver": SolverAgent("solver", client),
        "coder": CoderAgent("coder", client),
        "critic": CriticAgent("critic", client),
        "verifier": VerifierAgent("verifier", client),
        "refiner": RefinerAgent("refiner", client),
        "aggregator": AggregatorAgent("aggregator", client),
    }


def build_task(sample: dict, task_type: str):
    if task_type == "math":
        return TaskExample(
            task_id=sample["task_id"],
            task_type="math",
            prompt=sample.get("prompt") or sample.get("question") or "",
            answer=sample["answer"],
            tests=None,
            metadata={"dataset": "gsm8k"},
        )
    return TaskExample(
        task_id=sample["task_id"],
        task_type="code",
        prompt=sample["prompt"],
        answer=None,
        tests=sample["tests"],
        metadata={"dataset": "mbpp", "entry_point": sample["entry_point"], "tests": sample["tests"]},
    )


def evaluate_task(task, trace) -> TaskExecutionResult:
    if task.task_type == "math":
        return GSM8KTaskEvaluator().evaluate(task, trace)
    code = (
        trace.final_output.get("final_code")
        or trace.final_output.get("code")
        or trace.final_output.get("answer")
        or trace.final_output.get("final_answer")
        or ""
    )
    trace.final_output.setdefault("final_code", code)
    return MBPPTaskEvaluator(CodeRunner(timeout_seconds=5)).evaluate(task, trace)


if __name__ == "__main__":
    main()
