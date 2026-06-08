from famas.graph.graph_templates import build_graph_from_template


def test_fixed_baseline_templates_have_expected_shapes() -> None:
    cases = {
        "single_agent_math": {
            "entry": "solver",
            "exit": "aggregator",
            "edges": [("solver", "aggregator")],
        },
        "single_agent_code": {
            "entry": "coder",
            "exit": "aggregator",
            "edges": [("coder", "aggregator")],
        },
        "fixed_chain_math": {
            "entry": "planner",
            "exit": "aggregator",
            "edges": [("planner", "solver"), ("solver", "verifier"), ("verifier", "aggregator")],
        },
        "fixed_chain_code": {
            "entry": "planner",
            "exit": "aggregator",
            "edges": [("planner", "coder"), ("coder", "verifier"), ("verifier", "aggregator")],
        },
        "critic_refiner_math": {
            "entry": "planner",
            "exit": "aggregator",
            "edges": [
                ("planner", "solver"),
                ("solver", "critic"),
                ("critic", "refiner"),
                ("refiner", "verifier"),
                ("verifier", "aggregator"),
            ],
        },
        "critic_refiner_code": {
            "entry": "planner",
            "exit": "aggregator",
            "edges": [
                ("planner", "coder"),
                ("coder", "critic"),
                ("critic", "refiner"),
                ("refiner", "verifier"),
                ("verifier", "aggregator"),
            ],
        },
        "parallel_solver_math": {
            "entry": "planner",
            "exit": "verifier",
            "edges": [
                ("planner", "solver_1"),
                ("planner", "solver_2"),
                ("solver_1", "aggregator"),
                ("solver_2", "aggregator"),
                ("aggregator", "verifier"),
            ],
        },
        "parallel_coder_code": {
            "entry": "planner",
            "exit": "verifier",
            "edges": [
                ("planner", "coder_1"),
                ("planner", "coder_2"),
                ("coder_1", "aggregator"),
                ("coder_2", "aggregator"),
                ("aggregator", "verifier"),
            ],
        },
    }

    for template_name, expected in cases.items():
        graph = build_graph_from_template(template_name, {})
        assert graph.entry_node == expected["entry"]
        assert graph.exit_node == expected["exit"]
        assert graph.edges == expected["edges"]
        assert set(graph.nodes) == {node for edge in expected["edges"] for node in edge}
