from __future__ import annotations

from famas.core.schemas import AgentGraph, AgentNode


def build_graph_from_template(template_name: str, agent_registry: dict[str, object]) -> AgentGraph:
    fixed_templates = {
        "single_agent_math": (
            [("solver", "solver"), ("aggregator", "aggregator")],
            [("solver", "aggregator")],
            "solver",
            "aggregator",
        ),
        "single_agent_code": (
            [("coder", "coder"), ("aggregator", "aggregator")],
            [("coder", "aggregator")],
            "coder",
            "aggregator",
        ),
        "fixed_chain_math": (
            [("planner", "planner"), ("solver", "solver"), ("verifier", "verifier"), ("aggregator", "aggregator")],
            [("planner", "solver"), ("solver", "verifier"), ("verifier", "aggregator")],
            "planner",
            "aggregator",
        ),
        "fixed_chain_code": (
            [("planner", "planner"), ("coder", "coder"), ("verifier", "verifier"), ("aggregator", "aggregator")],
            [("planner", "coder"), ("coder", "verifier"), ("verifier", "aggregator")],
            "planner",
            "aggregator",
        ),
        "critic_refiner_math": (
            [
                ("planner", "planner"),
                ("solver", "solver"),
                ("critic", "critic"),
                ("refiner", "refiner"),
                ("verifier", "verifier"),
                ("aggregator", "aggregator"),
            ],
            [
                ("planner", "solver"),
                ("solver", "critic"),
                ("critic", "refiner"),
                ("refiner", "verifier"),
                ("verifier", "aggregator"),
            ],
            "planner",
            "aggregator",
        ),
        "critic_refiner_code": (
            [
                ("planner", "planner"),
                ("coder", "coder"),
                ("critic", "critic"),
                ("refiner", "refiner"),
                ("verifier", "verifier"),
                ("aggregator", "aggregator"),
            ],
            [
                ("planner", "coder"),
                ("coder", "critic"),
                ("critic", "refiner"),
                ("refiner", "verifier"),
                ("verifier", "aggregator"),
            ],
            "planner",
            "aggregator",
        ),
        "parallel_solver_math": (
            [
                ("planner", "planner"),
                ("solver_1", "solver"),
                ("solver_2", "solver"),
                ("aggregator", "aggregator"),
                ("verifier", "verifier"),
            ],
            [
                ("planner", "solver_1"),
                ("planner", "solver_2"),
                ("solver_1", "aggregator"),
                ("solver_2", "aggregator"),
                ("aggregator", "verifier"),
            ],
            "planner",
            "verifier",
        ),
        "parallel_coder_code": (
            [
                ("planner", "planner"),
                ("coder_1", "coder"),
                ("coder_2", "coder"),
                ("aggregator", "aggregator"),
                ("verifier", "verifier"),
            ],
            [
                ("planner", "coder_1"),
                ("planner", "coder_2"),
                ("coder_1", "aggregator"),
                ("coder_2", "aggregator"),
                ("aggregator", "verifier"),
            ],
            "planner",
            "verifier",
        ),
    }
    if template_name in fixed_templates:
        node_specs, edge_specs, entry_node, exit_node = fixed_templates[template_name]
        return _make_graph(
            template_name,
            node_specs,
            edge_specs,
            entry_node=entry_node,
            exit_node=exit_node,
        )
    if template_name == "single_agent":
        return _make_graph(
            template_name,
            [("solver", "solver")],
            [],
            entry_node="solver",
            exit_node="solver",
        )
    if template_name == "planner_solver":
        return _make_graph(
            template_name,
            [("planner", "planner"), ("solver", "solver")],
            [("planner", "solver")],
            entry_node="planner",
            exit_node="solver",
        )
    if template_name == "planner_solver_critic":
        return _make_graph(
            template_name,
            [("planner", "planner"), ("solver", "solver"), ("critic", "critic"), ("aggregator", "aggregator")],
            [("planner", "solver"), ("solver", "critic"), ("critic", "aggregator")],
            entry_node="planner",
            exit_node="aggregator",
        )
    if template_name == "coder_verifier":
        return _make_graph(
            template_name,
            [("coder", "coder"), ("verifier", "verifier"), ("aggregator", "aggregator")],
            [("coder", "verifier"), ("verifier", "aggregator")],
            entry_node="coder",
            exit_node="aggregator",
        )
    if template_name == "full_pipeline":
        return _make_graph(
            template_name,
            [
                ("planner", "planner"),
                ("solver", "solver"),
                ("coder", "coder"),
                ("critic", "critic"),
                ("verifier", "verifier"),
                ("refiner", "refiner"),
                ("aggregator", "aggregator"),
            ],
            [
                ("planner", "solver"),
                ("solver", "critic"),
                ("critic", "verifier"),
                ("verifier", "refiner"),
                ("refiner", "aggregator"),
            ],
            entry_node="planner",
            exit_node="aggregator",
        )
    raise ValueError(f"Unknown graph template: {template_name}")


def _make_graph(
    name: str,
    node_specs: list[tuple[str, str]],
    edge_specs: list[tuple[str, str]],
    *,
    entry_node: str,
    exit_node: str,
) -> AgentGraph:
    nodes = {
        node_id: AgentNode(node_id=node_id, role=role, prompt_template=f"{role}: {{prompt}}", config={})
        for node_id, role in node_specs
    }
    return AgentGraph(
        graph_id=name,
        nodes=nodes,
        edges=edge_specs,
        entry_node=entry_node,
        exit_node=exit_node,
    )
