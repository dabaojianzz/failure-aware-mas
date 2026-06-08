from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str = "mock-model"
    temperature: float = 0.2
    max_tokens: int = 1024
    api_key_env: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 3

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchConfig:
    beam_size: int = 3
    max_rounds: int = 3
    max_nodes: int = 6
    max_edges: int = 8
    lambda_cost: float = 0.0001
    mu_failure: float = 0.05
    mutation_operators: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    num_search_tasks: int = 20
    num_eval_tasks: int = 50
    num_runs: int = 1
    output_dir: str = "outputs"
    random_seed: int = 0
    verbose: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProjectConfig:
    task_type: str
    dataset_path: str
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task_name(self) -> str:
        return str(self.metadata.get("task_name") or Path(self.dataset_path).stem)

    @property
    def max_samples(self) -> int:
        if "max_samples" in self.metadata:
            return int(self.metadata["max_samples"])
        return max(self.experiment.num_search_tasks, self.experiment.num_eval_tasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "dataset_path": self.dataset_path,
            "llm": self.llm.to_dict(),
            "search": self.search.to_dict(),
            "experiment": self.experiment.to_dict(),
            "metadata": self.metadata,
        }


def load_project_config(path: str | Path) -> ProjectConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid config payload at {path!s}.")

    if "task" in raw:
        return _load_legacy_project_config(raw)
    return _load_flat_project_config(raw)


def load_search_overrides(path: str | Path) -> SearchConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid search config payload at {path!s}.")

    if "search" in raw and "objective" in raw:
        search_payload = raw.get("search", {})
        objective_payload = raw.get("objective", {})
        return SearchConfig(
            beam_size=int(search_payload.get("beam_width", search_payload.get("beam_size", 3))),
            max_rounds=int(search_payload.get("max_iterations", search_payload.get("max_rounds", 3))),
            max_nodes=int(search_payload.get("max_nodes", 6)),
            max_edges=int(search_payload.get("max_edges", 8)),
            lambda_cost=float(objective_payload.get("token_cost_penalty", 0.0001)),
            mu_failure=float(objective_payload.get("failure_penalty", 0.05)),
            mutation_operators=list(search_payload.get("mutation_operators", [])),
        )

    search_payload = raw.get("search", raw)
    return SearchConfig(
        beam_size=int(search_payload.get("beam_size", 3)),
        max_rounds=int(search_payload.get("max_rounds", 3)),
        max_nodes=int(search_payload.get("max_nodes", 6)),
        max_edges=int(search_payload.get("max_edges", 8)),
        lambda_cost=float(search_payload.get("lambda_cost", 0.0001)),
        mu_failure=float(search_payload.get("mu_failure", 0.05)),
        mutation_operators=list(search_payload.get("mutation_operators", [])),
    )


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass


def _load_legacy_project_config(raw: dict[str, Any]) -> ProjectConfig:
    task_payload = raw.get("task", {})
    runtime_payload = raw.get("runtime", {})
    search_payload = raw.get("search", {})
    experiment_payload = raw.get("experiment", {})

    llm_payload = runtime_payload.get("llm", {})
    llm_client_value = runtime_payload.get("llm_client", "mock")
    if isinstance(llm_client_value, dict):
        llm_payload = {**llm_client_value, **llm_payload}
        llm_provider = str(llm_payload.get("provider", "mock"))
    else:
        llm_provider = str(llm_client_value)
    return ProjectConfig(
        task_type=str(task_payload.get("type", "")),
        dataset_path=str(task_payload.get("data_path", "")),
        llm=LLMConfig(
            provider=llm_provider,
            model=str(llm_payload.get("model", f"{llm_provider}-model")),
            temperature=float(llm_payload.get("temperature", 0.2)),
            max_tokens=int(llm_payload.get("max_tokens", 1024)),
            api_key_env=llm_payload.get("api_key_env"),
            api_key=llm_payload.get("api_key"),
            base_url=llm_payload.get("base_url"),
            timeout_seconds=float(llm_payload.get("timeout_seconds", 60.0)),
            max_retries=int(llm_payload.get("max_retries", 3)),
        ),
        search=SearchConfig(
            beam_size=int(search_payload.get("beam_size", search_payload.get("beam_width", 3))),
            max_rounds=int(search_payload.get("max_rounds", search_payload.get("max_iterations", 3))),
            max_nodes=int(search_payload.get("max_nodes", 6)),
            max_edges=int(search_payload.get("max_edges", 8)),
            lambda_cost=float(search_payload.get("lambda_cost", 0.0001)),
            mu_failure=float(search_payload.get("mu_failure", 0.05)),
            mutation_operators=list(search_payload.get("mutation_operators", [])),
        ),
        experiment=ExperimentConfig(
            num_search_tasks=int(experiment_payload.get("num_search_tasks", task_payload.get("max_samples", 20))),
            num_eval_tasks=int(experiment_payload.get("num_eval_tasks", task_payload.get("max_samples", 50))),
            num_runs=int(experiment_payload.get("num_runs", 1)),
            output_dir=str(runtime_payload.get("output_dir", experiment_payload.get("output_dir", "outputs"))),
            random_seed=int(experiment_payload.get("random_seed", 0)),
            verbose=bool(experiment_payload.get("verbose", False)),
        ),
        metadata={
            "task_name": task_payload.get("name") or Path(str(task_payload.get("data_path", "dataset"))).stem,
            "max_samples": int(task_payload.get("max_samples", experiment_payload.get("num_eval_tasks", 50))),
            "baselines": list(task_payload.get("baselines", [])),
            "evaluation": raw.get("evaluation", {}),
            "raw_format": "legacy",
        },
    )


def _load_flat_project_config(raw: dict[str, Any]) -> ProjectConfig:
    return ProjectConfig(
        task_type=str(raw.get("task_type", "")),
        dataset_path=str(raw.get("dataset_path", "")),
        llm=LLMConfig(**raw.get("llm", {})),
        search=SearchConfig(**raw.get("search", {})),
        experiment=ExperimentConfig(**raw.get("experiment", {})),
        metadata={
            "task_name": raw.get("task_name") or Path(str(raw.get("dataset_path", "dataset"))).stem,
            "baselines": list(raw.get("baselines", [])),
            "raw_format": "flat",
        },
    )
