from __future__ import annotations

from famas.utils.config_utils import load_project_config, load_search_overrides


def test_load_legacy_project_config(tmp_path):
    config_path = tmp_path / "legacy.yaml"
    config_path.write_text(
        "\n".join(
            [
                "task:",
                "  name: gsm8k_sample",
                "  type: math",
                "  data_path: data/gsm8k_sample.jsonl",
                "  max_samples: 2",
                "  baselines:",
                "    - single_agent_math",
                "runtime:",
                "  llm_client: mock",
                "  output_dir: outputs",
                "experiment:",
                "  num_search_tasks: 3",
                "  num_eval_tasks: 4",
                "  random_seed: 7",
            ]
        ),
        encoding="utf-8",
    )

    config = load_project_config(config_path)

    assert config.task_type == "math"
    assert config.dataset_path == "data/gsm8k_sample.jsonl"
    assert config.experiment.random_seed == 7
    assert config.metadata["raw_format"] == "legacy"
    assert config.metadata["baselines"] == ["single_agent_math"]


def test_load_flat_project_config_and_search_overrides(tmp_path):
    project_path = tmp_path / "project.yaml"
    project_path.write_text(
        "\n".join(
            [
                'task_type: "code"',
                'dataset_path: "data/mbpp_sample.jsonl"',
                "llm:",
                '  provider: "mock"',
                "search:",
                "  beam_size: 5",
                "  max_rounds: 4",
                "experiment:",
                "  num_search_tasks: 6",
                "  random_seed: 11",
            ]
        ),
        encoding="utf-8",
    )
    search_path = tmp_path / "search.yaml"
    search_path.write_text(
        "\n".join(
            [
                "search:",
                "  beam_width: 2",
                "  max_iterations: 3",
                "objective:",
                "  token_cost_penalty: 0.002",
                "  failure_penalty: 0.2",
            ]
        ),
        encoding="utf-8",
    )

    project_config = load_project_config(project_path)
    search_config = load_search_overrides(search_path)

    assert project_config.task_type == "code"
    assert project_config.search.beam_size == 5
    assert project_config.experiment.random_seed == 11
    assert search_config.beam_size == 2
    assert search_config.max_rounds == 3
    assert search_config.lambda_cost == 0.002
    assert search_config.mu_failure == 0.2


def test_load_flat_project_config_with_mimo_llm_fields(tmp_path):
    project_path = tmp_path / "project.yaml"
    project_path.write_text(
        "\n".join(
            [
                'task_type: "math"',
                'dataset_path: "data/gsm8k_sample.jsonl"',
                "llm:",
                '  provider: "mimo"',
                '  model: "mimo-vl-1"',
                '  api_key_env: "MIMO_API_KEY"',
                '  base_url: "https://token-plan-cn.xiaomimimo.com/v1"',
                "  timeout_seconds: 30.0",
                "  max_retries: 5",
            ]
        ),
        encoding="utf-8",
    )

    project_config = load_project_config(project_path)

    assert project_config.llm.provider == "mimo"
    assert project_config.llm.api_key_env == "MIMO_API_KEY"
    assert project_config.llm.base_url == "https://token-plan-cn.xiaomimimo.com/v1"
    assert project_config.llm.timeout_seconds == 30.0
    assert project_config.llm.max_retries == 5
