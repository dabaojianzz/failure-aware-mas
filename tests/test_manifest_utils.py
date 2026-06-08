from __future__ import annotations

from famas.utils.manifest_utils import append_run_manifest, load_manifest


def test_append_run_manifest_creates_manifest_and_record(tmp_path):
    output_dir = tmp_path / "outputs"
    result_file = output_dir / "single_task_demo.json"
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text("{}", encoding="utf-8")

    record = append_run_manifest(
        output_dir=output_dir,
        run_type="single_task",
        task_type="math",
        task_name="gsm8k_sample",
        seed=7,
        config={"task_type": "math"},
        artifacts={"result_json": result_file},
        summary={"task_id": "gsm8k-1", "success": True},
    )

    manifest = load_manifest(output_dir / "manifest.json")

    assert record["run_type"] == "single_task"
    assert manifest["schema_version"] == "1.0"
    assert len(manifest["runs"]) == 1
    assert manifest["runs"][0]["artifacts"]["result_json"] == "outputs/single_task_demo.json"
    assert manifest["runs"][0]["summary"]["task_id"] == "gsm8k-1"


def test_append_run_manifest_appends_multiple_runs(tmp_path):
    output_dir = tmp_path / "outputs"
    for name in ["a.json", "b.json"]:
        artifact = output_dir / name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("{}", encoding="utf-8")

    append_run_manifest(
        output_dir=output_dir,
        run_type="single_task",
        task_type="math",
        task_name="demo",
        seed=1,
        config={},
        artifacts={"result_json": output_dir / "a.json"},
        summary={"task_id": "t1"},
    )
    append_run_manifest(
        output_dir=output_dir,
        run_type="search",
        task_type="math",
        task_name="demo",
        seed=2,
        config={},
        artifacts={"search_result_json": output_dir / "b.json"},
        summary={"best_graph_id": "g1"},
    )

    manifest = load_manifest(output_dir / "manifest.json")

    assert len(manifest["runs"]) == 2
    assert manifest["runs"][0]["run_type"] == "single_task"
    assert manifest["runs"][1]["run_type"] == "search"
