from __future__ import annotations

import json

from famas.core.schemas import AgentGraph, AgentNode, FailureRecord
from famas.utils.json_utils import dump_json, to_jsonable


def test_to_jsonable_handles_dataclasses_and_tuples():
    graph = AgentGraph(
        graph_id="g1",
        nodes={"solver": AgentNode(node_id="solver", role="solver", prompt_template="solve", config={})},
        edges=[("solver", "aggregator")],
        entry_node="solver",
        exit_node="aggregator",
    )
    failure = FailureRecord(
        failure_id="f1",
        node_id="solver",
        edge=("solver", "aggregator"),
        failure_type="F4_EXECUTION_ERROR",
        severity="high",
        description="missing answer",
        evidence={},
    )

    payload = to_jsonable({"graph": graph, "failure": failure})

    assert payload["graph"]["edges"] == [["solver", "aggregator"]]
    assert payload["failure"]["edge"] == ["solver", "aggregator"]


def test_dump_json_is_stable_and_sorts_keys(tmp_path):
    path = tmp_path / "payload.json"
    dump_json(path, {"b": 2, "a": {"d": 4, "c": 3}})

    content = path.read_text(encoding="utf-8")
    parsed = json.loads(content)

    assert parsed == {"a": {"c": 3, "d": 4}, "b": 2}
    assert content.index('"a"') < content.index('"b"')
