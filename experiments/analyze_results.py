from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from famas.evaluation.result_analyzer import ResultAnalyzer
from famas.utils.manifest_utils import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/manifest.json")
    parser.add_argument("--mode", choices=["manifest", "legacy"], default="manifest")
    args = parser.parse_args()

    path = Path(args.input)
    if args.mode == "manifest":
        summarize_manifest(path)
        return
    summarize_legacy(path)


def summarize_manifest(path: Path) -> None:
    analyzer = ResultAnalyzer()
    summary = analyzer.summarize_manifest(path)

    print(
        f"project={summary['project']} schema={summary['schema_version']} total_runs={summary['total_runs']}"
    )
    print(f"by_run_type={json.dumps(summary['by_run_type'], ensure_ascii=False, sort_keys=True)}")
    print(f"by_task_type={json.dumps(summary['by_task_type'], ensure_ascii=False, sort_keys=True)}")

    for run in summary["latest_runs"]:
        print(
            f"{run['run_id']}: type={run['run_type']} task={run['task_name']} "
            f"task_type={run['task_type']} ts={run['timestamp']}"
        )


def summarize_legacy(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "runs" in payload:
        manifest = load_manifest(path)
        print(f"Detected manifest at {path}. Re-run with --mode manifest for structured summary.")
        print(f"total_runs={len(manifest.get('runs', []))}")
        return

    for name, result in payload.items():
        metrics = result.get("metrics", {})
        print(
            f"{name}: success_rate={metrics.get('success_rate', 0):.3f}, "
            f"avg_tokens={metrics.get('average_tokens', 0):.1f}, "
            f"failure_rate={metrics.get('failure_rate', 0):.3f}"
        )


if __name__ == "__main__":
    main()
