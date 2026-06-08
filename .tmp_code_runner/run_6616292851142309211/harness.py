import json
from pathlib import Path

candidate_path = Path(__file__).with_name("candidate.py")
code = candidate_path.read_text(encoding="utf-8")
tests = json.loads('["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]')
result = {
    "syntax_ok": True,
    "tests_passed": 0,
    "total_tests": len(tests),
    "pass_rate": 0.0,
    "error_message": None,
}
namespace = {}
try:
    compiled = compile(code, str(candidate_path), "exec")
except SyntaxError as exc:
    result["syntax_ok"] = False
    result["error_message"] = f"syntax_error: {exc}"
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0)

try:
    exec(compiled, namespace, namespace)
except Exception as exc:
    result["error_message"] = f"code_exec_error: {exc}"
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0)

for test in tests:
    try:
        exec(test, namespace, namespace)
        result["tests_passed"] += 1
    except Exception as exc:
        result["error_message"] = f"test_exec_error: {exc}"
        break

if result["total_tests"] > 0:
    result["pass_rate"] = result["tests_passed"] / result["total_tests"]
else:
    result["pass_rate"] = 1.0

print(json.dumps(result, ensure_ascii=False))
