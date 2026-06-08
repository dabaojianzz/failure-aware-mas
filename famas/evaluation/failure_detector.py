from __future__ import annotations

import ast
import json
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from typing import Any

from famas.core.schemas import ExecutionTrace, FailureRecord
from famas.evaluation.metrics import TaskExecutionResult


class FailureType(str, Enum):
    F1_FORMAT_ERROR = "F1_FORMAT_ERROR"
    F2_TASK_DECOMPOSITION_MISSING = "F2_TASK_DECOMPOSITION_MISSING"
    F3_TASK_DECOMPOSITION_REDUNDANT = "F3_TASK_DECOMPOSITION_REDUNDANT"
    F4_EXECUTION_ERROR = "F4_EXECUTION_ERROR"
    F5_REASONING_OR_CODE_ERROR = "F5_REASONING_OR_CODE_ERROR"
    F6_ROLE_DEVIATION = "F6_ROLE_DEVIATION"
    F7_INTER_AGENT_CONFLICT = "F7_INTER_AGENT_CONFLICT"
    F8_INFORMATION_LOSS = "F8_INFORMATION_LOSS"
    F9_VERIFICATION_MISS = "F9_VERIFICATION_MISS"
    F10_COST_OVER_BUDGET = "F10_COST_OVER_BUDGET"


@dataclass
class FailureReport:
    task_id: str
    graph_id: str
    failure_types: list[FailureType]
    records: list[FailureRecord] = field(default_factory=list)
    failure_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class FailureDetector:
    REQUIRED_FIELDS: dict[str, dict[str, type]] = {
        "planner": {
            "task_summary": str,
            "subtasks": list,
            "assumptions": list,
            "risk_points": list,
        },
        "solver": {
            "subtask_id": str,
            "answer": str,
            "reasoning_summary": str,
            "used_inputs": list,
        },
        "coder": {
            "code": str,
            "reasoning_summary": str,
            "edge_cases_considered": list,
        },
        "critic": {
            "target_node": str,
            "verdict": str,
            "failure_types": list,
            "reason": str,
            "repair_suggestion": str,
        },
        "verifier": {
            "verdict": str,
            "checked_items": list,
            "detected_errors": list,
            "can_accept": bool,
        },
        "refiner": {
            "refined_answer": str,
            "refined_code": str,
            "changes": list,
        },
        "aggregator": {
            "final_answer": str,
            "final_code": str,
            "used_subtasks": list,
            "conflicts_found": list,
        },
    }

    def detect(
        self,
        *,
        trace: ExecutionTrace,
        task_result: TaskExecutionResult | None = None,
    ) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        task_type = trace.metrics.get("task_type", task_result.task_type if task_result else "")

        failures.extend(self._detect_format_errors(trace))
        failures.extend(self._detect_task_decomposition_missing(trace, task_type))
        failures.extend(self._detect_task_decomposition_redundant(trace))
        failures.extend(self._detect_execution_errors(trace))
        failures.extend(self._detect_reasoning_or_code_errors(trace, task_result, task_type))
        failures.extend(self._detect_role_deviation(trace))
        failures.extend(self._detect_inter_agent_conflict(trace))
        failures.extend(self._detect_information_loss(trace))
        failures.extend(self._detect_verification_miss(trace, task_result))
        failures.extend(self._detect_cost_over_budget(trace))

        trace.failures = failures
        return failures

    def analyze(self, *, trace: ExecutionTrace, task_result: TaskExecutionResult) -> FailureReport:
        records = self.detect(trace=trace, task_result=task_result)
        counts = Counter(record.failure_type for record in records)
        failure_types = [FailureType(record.failure_type) for record in records]
        notes = [record.description for record in records]
        return FailureReport(
            task_id=trace.task_id,
            graph_id=trace.graph_id,
            failure_types=failure_types,
            records=records,
            failure_counts=dict(counts),
            notes=notes,
        )

    def _detect_format_errors(self, trace: ExecutionTrace) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        for node_id, output in trace.node_outputs.items():
            role = output.role
            required_fields = self.REQUIRED_FIELDS.get(role, {})
            content = output.content
            invalid_json = not self._is_json_object(output.raw_text)
            missing_fields = [field for field in required_fields if field not in content]
            wrong_types = [
                field
                for field, expected_type in required_fields.items()
                if field in content and not self._matches_expected_field(role=role, field=field, value=content[field], expected_type=expected_type)
            ]
            if invalid_json or missing_fields or wrong_types:
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F1_FORMAT_ERROR,
                        node_id=node_id,
                        severity="high",
                        description="Agent output has JSON/schema format issues.",
                        evidence={
                            "invalid_json": invalid_json,
                            "missing_fields": missing_fields,
                            "wrong_types": wrong_types,
                            "raw_text": output.raw_text,
                            "content": content,
                        },
                    )
                )
        return failures

    def _detect_task_decomposition_missing(self, trace: ExecutionTrace, task_type: str) -> list[FailureRecord]:
        planner = self._find_first_by_role(trace, "planner")
        if planner is None:
            return []
        subtasks = planner.content.get("subtasks", [])
        summary_text = " ".join(
            str(planner.content.get(key, ""))
            for key in ("task_summary", "assumptions", "risk_points")
        ).lower()
        missing = not subtasks
        if task_type == "code":
            missing = missing or not any(keyword in summary_text for keyword in ["input", "output", "edge", "boundary"])
        if task_type == "math":
            missing = missing or not any(keyword in summary_text for keyword in ["known", "unknown", "goal", "target"])
        if not missing:
            return []
        return [
            self._make_record(
                trace=trace,
                failure_type=FailureType.F2_TASK_DECOMPOSITION_MISSING,
                node_id=planner.agent_id,
                severity="high",
                description="Planner decomposition is missing required task structure.",
                evidence={"planner_output": planner.content, "task_type": task_type},
            )
        ]

    def _detect_task_decomposition_redundant(self, trace: ExecutionTrace) -> list[FailureRecord]:
        planner = self._find_first_by_role(trace, "planner")
        if planner is None:
            return []
        descriptions = [self._subtask_description(item) for item in planner.content.get("subtasks", [])]
        for left_index, left in enumerate(descriptions):
            for right in descriptions[left_index + 1 :]:
                if left and right and SequenceMatcher(None, left.lower(), right.lower()).ratio() >= 0.85:
                    return [
                        self._make_record(
                            trace=trace,
                            failure_type=FailureType.F3_TASK_DECOMPOSITION_REDUNDANT,
                            node_id=planner.agent_id,
                            severity="medium",
                            description="Planner generated highly similar subtasks.",
                            evidence={"descriptions": descriptions},
                        )
                    ]
        return []

    def _detect_execution_errors(self, trace: ExecutionTrace) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        for node_id, output in trace.node_outputs.items():
            role = output.role
            content = output.content
            if role == "solver" and not str(content.get("answer", "")).strip():
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F4_EXECUTION_ERROR,
                        node_id=node_id,
                        severity="high",
                        description="Solver did not provide a usable answer.",
                        evidence=content,
                    )
                )
            if role == "coder":
                code = str(content.get("code", "")).strip()
                if not code:
                    failures.append(
                        self._make_record(
                            trace=trace,
                            failure_type=FailureType.F4_EXECUTION_ERROR,
                            node_id=node_id,
                            severity="high",
                            description="Coder output is empty.",
                            evidence=content,
                        )
                    )
                else:
                    try:
                        ast.parse(code)
                    except SyntaxError as exc:
                        failures.append(
                            self._make_record(
                                trace=trace,
                                failure_type=FailureType.F4_EXECUTION_ERROR,
                                node_id=node_id,
                                severity="high",
                                description="Coder generated unparsable Python code.",
                                evidence={"code": code, "syntax_error": str(exc)},
                            )
                        )
            if output.status == "failed":
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F4_EXECUTION_ERROR,
                        node_id=node_id,
                        severity="high",
                        description="Agent reported execution failure.",
                        evidence=content,
                    )
                )
        return failures

    def _detect_reasoning_or_code_errors(
        self,
        trace: ExecutionTrace,
        task_result: TaskExecutionResult | None,
        task_type: str,
    ) -> list[FailureRecord]:
        if task_result is None or task_result.success:
            return []
        description = (
            "Final math answer mismatched the reference."
            if task_type == "math"
            else "Generated code failed the provided tests."
        )
        return [
            self._make_record(
                trace=trace,
                failure_type=FailureType.F5_REASONING_OR_CODE_ERROR,
                node_id=None,
                severity="high",
                description=description,
                evidence={
                    "predicted": task_result.predicted,
                    "reference": task_result.reference,
                    "verifier_output": task_result.verifier_output,
                },
            )
        ]

    def _detect_role_deviation(self, trace: ExecutionTrace) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        for node_id, output in trace.node_outputs.items():
            content = output.content
            if output.role == "verifier" and any(key in content for key in ["answer", "final_answer", "code", "final_code"]):
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F6_ROLE_DEVIATION,
                        node_id=node_id,
                        severity="medium",
                        description="Verifier produced a solution artifact instead of only validating.",
                        evidence=content,
                    )
                )
            if output.role == "critic" and any(key in content for key in ["answer", "final_answer", "code", "final_code"]):
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F6_ROLE_DEVIATION,
                        node_id=node_id,
                        severity="medium",
                        description="Critic produced a final solution artifact instead of critique only.",
                        evidence=content,
                    )
                )
            if output.role == "aggregator":
                has_used_subtasks = bool(content.get("used_subtasks"))
                has_conflicts_field = "conflicts_found" in content
                if not has_used_subtasks and not has_conflicts_field:
                    failures.append(
                        self._make_record(
                            trace=trace,
                            failure_type=FailureType.F6_ROLE_DEVIATION,
                            node_id=node_id,
                            severity="medium",
                            description="Aggregator did not reference upstream results.",
                            evidence=content,
                        )
                    )
        return failures

    def _detect_inter_agent_conflict(self, trace: ExecutionTrace) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        answer_candidates = self._collect_candidates(trace, role="solver", key="answer")
        code_candidates = self._collect_candidates(trace, role="coder", key="code")
        if len(set(answer_candidates.values())) > 1 or len(set(code_candidates.values())) > 1:
            failures.append(
                self._make_record(
                    trace=trace,
                    failure_type=FailureType.F7_INTER_AGENT_CONFLICT,
                    node_id=None,
                    severity="high",
                    description="Parallel agents produced conflicting candidate outputs.",
                    evidence={"answers": answer_candidates, "codes": code_candidates},
                )
            )
        critic_fail = any(
            output.role == "critic" and str(output.content.get("verdict", "")).lower() == "fail"
            for output in trace.node_outputs.values()
        )
        aggregator = self._find_first_by_role(trace, "aggregator")
        if critic_fail and aggregator is not None:
            final_code = aggregator.content.get("final_code")
            final_answer = aggregator.content.get("final_answer")
            if final_code and final_code in code_candidates.values():
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F7_INTER_AGENT_CONFLICT,
                        node_id=aggregator.agent_id,
                        severity="high",
                        description="Aggregator adopted a criticized code candidate unchanged.",
                        evidence={"final_code": final_code, "coder_candidates": code_candidates},
                    )
                )
            if final_answer and final_answer in answer_candidates.values():
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F7_INTER_AGENT_CONFLICT,
                        node_id=aggregator.agent_id,
                        severity="high",
                        description="Aggregator adopted a criticized answer candidate unchanged.",
                        evidence={"final_answer": final_answer, "solver_candidates": answer_candidates},
                    )
                )
        return failures

    def _detect_information_loss(self, trace: ExecutionTrace) -> list[FailureRecord]:
        failures: list[FailureRecord] = []
        planner = self._find_first_by_role(trace, "planner")
        aggregator = self._find_first_by_role(trace, "aggregator")
        if planner is not None and aggregator is not None:
            planner_subtasks = {
                self._subtask_id(item, index)
                for index, item in enumerate(planner.content.get("subtasks", []), start=1)
                if self._subtask_id(item, index)
            }
            used_subtasks = set(aggregator.content.get("used_subtasks", []))
            if planner_subtasks and planner_subtasks - used_subtasks:
                failures.append(
                    self._make_record(
                        trace=trace,
                        failure_type=FailureType.F8_INFORMATION_LOSS,
                        node_id=aggregator.agent_id,
                        severity="medium",
                        description="Aggregator did not reference all planned subtasks.",
                        evidence={"planner_subtasks": sorted(planner_subtasks), "used_subtasks": sorted(used_subtasks)},
                    )
                )
        for message in trace.edge_messages:
            if message["source"] == "planner" and "subtasks" in message["message"]:
                target_output = trace.node_outputs.get(message["target"])
                if target_output and target_output.role in {"coder", "solver"}:
                    content_text = json.dumps(target_output.content, ensure_ascii=False)
                    if "used_inputs" not in target_output.content and "reasoning_summary" not in target_output.content and "reasoning" not in target_output.content:
                        failures.append(
                            self._make_record(
                                trace=trace,
                                failure_type=FailureType.F8_INFORMATION_LOSS,
                                node_id=target_output.agent_id,
                                severity="medium",
                                description="Downstream node did not appear to use planner outputs.",
                                evidence={"target_output": target_output.content, "planner_message": message["message"]},
                            )
                        )
                    elif "subtask" not in content_text.lower():
                        failures.append(
                            self._make_record(
                                trace=trace,
                                failure_type=FailureType.F8_INFORMATION_LOSS,
                                node_id=target_output.agent_id,
                                severity="low",
                                description="Downstream node did not explicitly reference planner subtask structure.",
                                evidence={"target_output": target_output.content, "planner_message": message["message"]},
                            )
                        )
        return failures

    def _detect_verification_miss(
        self,
        trace: ExecutionTrace,
        task_result: TaskExecutionResult | None,
    ) -> list[FailureRecord]:
        if task_result is None or task_result.success:
            return []
        verifier = self._find_first_by_role(trace, "verifier")
        if verifier is None:
            return []
        if str(verifier.content.get("verdict", "")).lower() != "pass":
            return []
        return [
            self._make_record(
                trace=trace,
                failure_type=FailureType.F9_VERIFICATION_MISS,
                node_id=verifier.agent_id,
                severity="high",
                description="Verifier accepted a result that is actually incorrect.",
                evidence={"verifier_output": verifier.content, "task_result": task_result.verifier_output},
            )
        ]

    def _detect_cost_over_budget(self, trace: ExecutionTrace) -> list[FailureRecord]:
        budget = trace.metrics.get("budget", {})
        max_tokens = budget.get("max_tokens")
        max_calls = budget.get("max_llm_calls")
        total_tokens = trace.metrics.get("total_tokens", 0)
        llm_calls = trace.metrics.get("llm_calls", len(trace.node_outputs))
        over_tokens = max_tokens is not None and total_tokens > max_tokens
        over_calls = max_calls is not None and llm_calls > max_calls
        if not over_tokens and not over_calls:
            return []
        return [
            self._make_record(
                trace=trace,
                failure_type=FailureType.F10_COST_OVER_BUDGET,
                node_id=None,
                severity="medium",
                description="Execution exceeded the configured token or LLM call budget.",
                evidence={
                    "total_tokens": total_tokens,
                    "llm_calls": llm_calls,
                    "budget": budget,
                },
            )
        ]

    def _find_first_by_role(self, trace: ExecutionTrace, role: str):
        for output in trace.node_outputs.values():
            if output.role == role:
                return output
        return None

    def _collect_candidates(self, trace: ExecutionTrace, *, role: str, key: str) -> dict[str, str]:
        candidates: dict[str, str] = {}
        for node_id, output in trace.node_outputs.items():
            if output.role != role:
                continue
            value = output.content.get(key)
            if value:
                candidates[node_id] = str(value)
        return candidates

    def _is_json_object(self, raw_text: str) -> bool:
        try:
            parsed = json.loads(raw_text)
        except Exception:
            return False
        return isinstance(parsed, dict)

    def _matches_expected_field(self, *, role: str, field: str, value: Any, expected_type: type) -> bool:
        if isinstance(value, expected_type):
            return True
        if value is None:
            return field in {"repair_suggestion", "detected_errors"}
        if role == "planner":
            if field == "subtasks":
                return isinstance(value, list)
            if field in {"assumptions", "risk_points"}:
                return isinstance(value, (list, str))
        if role == "solver":
            if field in {"subtask_id", "answer"}:
                return isinstance(value, (str, int, float))
            if field == "used_inputs":
                return isinstance(value, (list, dict, str))
        if role == "coder":
            if field == "code":
                return isinstance(value, (str, list))
            if field == "edge_cases_considered":
                return isinstance(value, (list, str))
        if role == "critic":
            if field == "target_node":
                return isinstance(value, (str, int, float))
            if field == "verdict":
                return isinstance(value, (str, bool))
            if field == "failure_types":
                return isinstance(value, (list, str))
            if field in {"reason", "repair_suggestion"}:
                return isinstance(value, (str, list))
        if role == "verifier":
            if field == "verdict":
                return isinstance(value, (str, bool))
            if field == "checked_items":
                return isinstance(value, (list, str))
            if field == "detected_errors":
                return isinstance(value, (list, str, type(None)))
            if field == "can_accept":
                return isinstance(value, (bool, str))
        if role == "refiner":
            if field == "refined_answer":
                return isinstance(value, (str, int, float))
            if field == "refined_code":
                return isinstance(value, (str, list))
            if field == "changes":
                return isinstance(value, (list, dict, str))
        if role == "aggregator":
            if field in {"final_answer", "final_code"}:
                return isinstance(value, (str, int, float))
            if field == "used_subtasks":
                return isinstance(value, (list, str))
            if field == "conflicts_found":
                return isinstance(value, (list, bool, str))
        return False

    def _subtask_description(self, item: Any) -> str:
        if isinstance(item, dict):
            return str(item.get("description", ""))
        return str(item)

    def _subtask_id(self, item: Any, index: int) -> str:
        if isinstance(item, dict):
            value = item.get("id")
            return str(value) if value else ""
        return f"s{index}"

    def _make_record(
        self,
        *,
        trace: ExecutionTrace,
        failure_type: FailureType,
        node_id: str | None,
        severity: str,
        description: str,
        evidence: dict[str, Any],
        edge: tuple[str, str] | None = None,
    ) -> FailureRecord:
        return FailureRecord(
            failure_id=f"{trace.task_id}:{failure_type.value}:{len(trace.failures) + 1}",
            node_id=node_id,
            edge=edge,
            failure_type=failure_type.value,
            severity=severity,
            description=description,
            evidence=evidence,
        )
