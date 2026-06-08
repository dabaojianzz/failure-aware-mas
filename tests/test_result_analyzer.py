from __future__ import annotations

from famas.evaluation.result_analyzer import ResultAnalyzer
from famas.utils.manifest_utils import append_run_manifest


def test_result_analyzer_summarize_manifest(tmp_path):
    output_dir = tmp_path / "outputs"
    artifact = output_dir / "search_demo.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("{}", encoding="utf-8")

    append_run_manifest(
        output_dir=output_dir,
        run_type="search",
        task_type="math",
        task_name="gsm8k_sample",
        seed=3,
        config={"task_type": "math"},
        artifacts={"search_result_json": artifact},
        summary={"best_graph_id": "g1"},
    )

    summary = ResultAnalyzer().summarize_manifest(output_dir / "manifest.json")

    assert summary["project"] == "failure_aware_mas"
    assert summary["total_runs"] == 1
    assert summary["by_run_type"] == {"search": 1}
    assert summary["by_task_type"] == {"math": 1}
    assert summary["latest_runs"][0]["summary"]["best_graph_id"] == "g1"
