from famas.graph.graph_mutation import generate_mutations, is_valid_graph, mutate_graph
from famas.graph.graph_templates import build_graph_from_template


def test_generate_mutations_adds_critic_for_reasoning_failures() -> None:
    graph = build_graph_from_template("single_agent_math", {})
    mutations = generate_mutations(
        graph,
        failure_stats={"F5_REASONING_OR_CODE_ERROR": 3},
        max_nodes=8,
        max_edges=12,
    )

    assert any("critic" in mutated.nodes for mutated in mutations)
    assert all(is_valid_graph(mutated, max_nodes=8, max_edges=12) for mutated in mutations)


def test_generate_mutations_adds_verifier_before_aggregator() -> None:
    graph = build_graph_from_template("single_agent_code", {})
    mutations = generate_mutations(
        graph,
        failure_stats={"F9_VERIFICATION_MISS": 2},
        max_nodes=8,
        max_edges=12,
    )

    assert any("verifier" in mutated.nodes and ("verifier", "aggregator") in mutated.edges for mutated in mutations)


def test_generate_mutations_can_add_parallel_and_simplify() -> None:
    graph = build_graph_from_template("critic_refiner_math", {})
    mutations = generate_mutations(
        graph,
        failure_stats={
            "F5_REASONING_OR_CODE_ERROR": 4,
            "F10_COST_OVER_BUDGET": 5,
        },
        max_nodes=10,
        max_edges=16,
    )

    assert any("solver_2" in mutated.nodes or "solver_1" in mutated.nodes for mutated in mutations)
    assert any(len(mutated.nodes) < len(graph.nodes) for mutated in mutations)
    assert all(is_valid_graph(mutated, max_nodes=10, max_edges=16) for mutated in mutations)


def test_mutate_graph_compatibility_wrapper_returns_valid_graph() -> None:
    graph = build_graph_from_template("fixed_chain_math", {})
    mutated = mutate_graph(graph, "add_critic_after_solver")

    assert mutated.graph_id != graph.graph_id
    assert is_valid_graph(mutated, max_nodes=10, max_edges=16)
