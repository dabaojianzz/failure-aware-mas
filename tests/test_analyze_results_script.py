from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from famas.utils.manifest_utils import append_run_manifest


def test_analyze_results_manifest_mode(tmp_path):
    output_dir = tmp_path / "outputs"
    artifact = output_dir / "single_task_demo.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("{}", encoding="utf-8")

    append_run_manifest(
        output_dir=output_dir,
        run_type="single_task",
        task_type="math",
        task_name="demo",
        seed=0,
        config={},
        artifacts={"result_json": artifact},
        summary={"task_id": "t1", "success": True},
    )

    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "experiments/analyze_results.py",
            "--input",
            str(output_dir / "manifest.json"),
            "--mode",
            "manifest",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "total_runs=1" in result.stdout
    assert "single_task" in result.stdout


def test_analyze_results_legacy_mode(tmp_path):
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "baseline_a": {
                    "metrics": {
                        "success_rate": 0.5,
                        "average_tokens": 123.0,
                        "failure_rate": 0.5,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "experiments/analyze_results.py",
            "--input",
            str(legacy_path),
            "--mode",
            "legacy",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "baseline_a: success_rate=0.500" in result.stdout
