from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class CodeExecutionResult:
    syntax_ok: bool
    tests_passed: int
    total_tests: int
    pass_rate: float
    error_message: str | None = None

    @property
    def passed(self) -> bool:
        return self.syntax_ok and self.total_tests == self.tests_passed

    def to_dict(self) -> dict:
        return asdict(self)


class CodeRunner:
    def __init__(self, timeout_seconds: int = 5, python_executable: str | None = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.python_executable = python_executable or sys.executable
        self.workspace_tmp_dir = Path.cwd() / ".tmp_code_runner"
        self.workspace_tmp_dir.mkdir(parents=True, exist_ok=True)

    def run(self, code: str, tests: list[str]) -> CodeExecutionResult:
        run_id = f"run_{abs(hash((code, tuple(tests))))}"
        work_dir = self.workspace_tmp_dir / run_id
        work_dir.mkdir(parents=True, exist_ok=True)
        candidate_path = work_dir / "candidate.py"
        harness_path = work_dir / "harness.py"

        candidate_path.write_text(code, encoding="utf-8")
        harness_path.write_text(self._build_harness(tests), encoding="utf-8")

        try:
            completed = subprocess.run(
                [self.python_executable, str(harness_path)],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return CodeExecutionResult(
                syntax_ok=True,
                tests_passed=0,
                total_tests=len(tests),
                pass_rate=0.0,
                error_message="timeout",
            )

        stdout = completed.stdout.strip()
        if not stdout:
            return CodeExecutionResult(
                syntax_ok=False,
                tests_passed=0,
                total_tests=len(tests),
                pass_rate=0.0,
                error_message=(completed.stderr or "empty harness output").strip(),
            )

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            return CodeExecutionResult(
                syntax_ok=False,
                tests_passed=0,
                total_tests=len(tests),
                pass_rate=0.0,
                error_message=(completed.stderr or stdout).strip(),
            )

        return CodeExecutionResult(
            syntax_ok=bool(payload.get("syntax_ok", False)),
            tests_passed=int(payload.get("tests_passed", 0)),
            total_tests=int(payload.get("total_tests", len(tests))),
            pass_rate=float(payload.get("pass_rate", 0.0)),
            error_message=payload.get("error_message"),
        )

    def _build_harness(self, tests: list[str]) -> str:
        tests_json = json.dumps(tests, ensure_ascii=False)
        return f"""\
import json
from pathlib import Path

candidate_path = Path(__file__).with_name("candidate.py")
code = candidate_path.read_text(encoding="utf-8")
tests = json.loads({tests_json!r})
result = {{
    "syntax_ok": True,
    "tests_passed": 0,
    "total_tests": len(tests),
    "pass_rate": 0.0,
    "error_message": None,
}}
namespace = {{}}
try:
    compiled = compile(code, str(candidate_path), "exec")
except SyntaxError as exc:
    result["syntax_ok"] = False
    result["error_message"] = f"syntax_error: {{exc}}"
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0)

try:
    exec(compiled, namespace, namespace)
except Exception as exc:
    result["error_message"] = f"code_exec_error: {{exc}}"
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0)

for test in tests:
    try:
        exec(test, namespace, namespace)
        result["tests_passed"] += 1
    except Exception as exc:
        result["error_message"] = f"test_exec_error: {{exc}}"
        break

if result["total_tests"] > 0:
    result["pass_rate"] = result["tests_passed"] / result["total_tests"]
else:
    result["pass_rate"] = 1.0

print(json.dumps(result, ensure_ascii=False))
"""
