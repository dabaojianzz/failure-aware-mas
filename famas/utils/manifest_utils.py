from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from famas.utils.json_utils import dump_json, to_jsonable


MANIFEST_SCHEMA_VERSION = "1.0"


def append_run_manifest(
    *,
    output_dir: str | Path,
    run_type: str,
    task_type: str,
    task_name: str,
    seed: int | None,
    config: dict[str, Any],
    artifacts: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    output_dir_path = Path(output_dir)
    manifest_path = output_dir_path / "manifest.json"
    manifest = load_manifest(manifest_path)

    timestamp = datetime.now(timezone.utc).isoformat()
    run_id = build_run_id(
        run_type=run_type,
        task_type=task_type,
        task_name=task_name,
        timestamp=timestamp,
    )
    record = {
        "run_id": run_id,
        "run_type": run_type,
        "task_type": task_type,
        "task_name": task_name,
        "timestamp": timestamp,
        "seed": seed,
        "config": to_jsonable(config),
        "artifacts": _normalize_artifacts(output_dir_path=output_dir_path, artifacts=artifacts),
        "summary": to_jsonable(summary),
    }
    manifest["runs"].append(record)
    dump_json(manifest_path, manifest)
    return record


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "project": "failure_aware_mas",
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "runs": [],
    }


def build_run_id(*, run_type: str, task_type: str, task_name: str, timestamp: str) -> str:
    compact_ts = (
        timestamp.replace("-", "")
        .replace(":", "")
        .replace("+00:00", "Z")
        .replace(".", "")
        .replace("T", "T")
    )
    safe_task_name = task_name.replace(" ", "_")
    return f"{compact_ts}_{run_type}_{task_type}_{safe_task_name}"


def _normalize_artifacts(*, output_dir_path: Path, artifacts: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in artifacts.items():
        normalized[key] = _normalize_artifact_value(output_dir_path=output_dir_path, value=value)
    return normalized


def _normalize_artifact_value(*, output_dir_path: Path, value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _normalize_artifact_value(output_dir_path=output_dir_path, value=item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_artifact_value(output_dir_path=output_dir_path, value=item) for item in value]
    if isinstance(value, Path):
        return _to_relative_artifact_path(output_dir_path=output_dir_path, artifact_path=value)
    if isinstance(value, str):
        candidate = Path(value)
        if candidate.exists():
            return _to_relative_artifact_path(output_dir_path=output_dir_path, artifact_path=candidate)
    return value


def _to_relative_artifact_path(*, output_dir_path: Path, artifact_path: Path) -> str:
    artifact_path = artifact_path.resolve()
    try:
        return artifact_path.relative_to(output_dir_path.resolve().parent).as_posix()
    except ValueError:
        return artifact_path.as_posix()
