from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from famas.evaluation.metrics import BatchMetrics
from famas.utils.manifest_utils import load_manifest


class ResultAnalyzer:
    def write_summary(self, output_dir: str | Path, metrics_by_name: dict[str, BatchMetrics]) -> dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        markdown_path = output_path / "results.md"
        csv_path = output_path / "results.csv"
        json_path = output_path / "results.json"

        markdown_lines = [
            "| name | total_tasks | success_rate | average_score | average_tokens | failure_rate |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        csv_rows: list[dict[str, Any]] = []
        json_payload: dict[str, Any] = {}

        for name, metrics in metrics_by_name.items():
            markdown_lines.append(
                f"| {name} | {metrics.total_tasks} | {metrics.success_rate:.3f} | {metrics.average_score:.3f} | {metrics.average_tokens:.1f} | {metrics.failure_rate:.3f} |"
            )
            row = {
                "name": name,
                "total_tasks": metrics.total_tasks,
                "success_rate": metrics.success_rate,
                "average_score": metrics.average_score,
                "average_tokens": metrics.average_tokens,
                "average_latency_ms": metrics.average_latency_ms,
                "failure_rate": metrics.failure_rate,
            }
            csv_rows.append(row)
            json_payload[name] = row | {"failure_type_counts": metrics.failure_type_counts}

        markdown_path.write_text("\n".join(markdown_lines), encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()) if csv_rows else ["name"])
            writer.writeheader()
            writer.writerows(csv_rows)
        json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"markdown": str(markdown_path), "csv": str(csv_path), "json": str(json_path)}

    def summarize_manifest(self, manifest_path: str | Path) -> dict[str, Any]:
        manifest = load_manifest(manifest_path)
        runs = manifest.get("runs", [])

        by_run_type: dict[str, int] = {}
        by_task_type: dict[str, int] = {}
        latest_runs: list[dict[str, Any]] = []
        for run in runs:
            run_type = str(run.get("run_type", "unknown"))
            task_type = str(run.get("task_type", "unknown"))
            by_run_type[run_type] = by_run_type.get(run_type, 0) + 1
            by_task_type[task_type] = by_task_type.get(task_type, 0) + 1

        latest_runs = sorted(
            runs,
            key=lambda item: str(item.get("timestamp", "")),
            reverse=True,
        )[:10]

        return {
            "project": manifest.get("project", "unknown"),
            "schema_version": manifest.get("schema_version", "unknown"),
            "total_runs": len(runs),
            "by_run_type": by_run_type,
            "by_task_type": by_task_type,
            "latest_runs": [
                {
                    "run_id": run.get("run_id"),
                    "run_type": run.get("run_type"),
                    "task_type": run.get("task_type"),
                    "task_name": run.get("task_name"),
                    "timestamp": run.get("timestamp"),
                    "summary": run.get("summary", {}),
                    "artifacts": run.get("artifacts", {}),
                }
                for run in latest_runs
            ],
        }
