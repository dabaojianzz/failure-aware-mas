from famas.core.schemas import AgentGraph, AgentNode, FailureRecord, TaskExample


def test_core_schema_fields_match_expected_shape() -> None:
    task = TaskExample(
        task_id="t1",
        task_type="math",
        prompt="2+3=?",
        answer="5",
        tests=None,
        metadata={"split": "dev"},
    )
    node = AgentNode(
        node_id="solver",
        role="solver",
        prompt_template="Solve: {prompt}",
        config={"temperature": 0.0},
    )
    graph = AgentGraph(
        graph_id="g1",
        nodes={"solver": node},
        edges=[],
        entry_node="solver",
        exit_node="solver",
    )
    failure = FailureRecord(
        failure_id="f1",
        node_id="solver",
        edge=None,
        failure_type="reasoning_failure",
        severity="medium",
        description="Wrong arithmetic",
        evidence={"predicted": "6", "gold": "5"},
    )

    assert task.task_type == "math"
    assert graph.entry_node == "solver"
    assert failure.severity == "medium"
