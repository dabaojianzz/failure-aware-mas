from __future__ import annotations

from copy import deepcopy
from typing import Iterable

from famas.core.schemas import AgentGraph, AgentNode


DEFAULT_MAX_NODES = 12
DEFAULT_MAX_EDGES = 24


def generate_mutations(
    graph: AgentGraph,
    failure_stats: dict[str, int] | None,
    *,
    max_nodes: int = DEFAULT_MAX_NODES,
    max_edges: int = DEFAULT_MAX_EDGES,
) -> list[AgentGraph]:
    failure_stats = failure_stats or {}
    candidates: list[AgentGraph] = []

    if _count(failure_stats, ["F5_REASONING_OR_CODE_ERROR", "F7_INTER_AGENT_CONFLICT"]) > 0:
        candidates.extend(_add_critic_after_solver_or_coder(graph))

    if _count(failure_stats, ["F9_VERIFICATION_MISS"]) > 0:
        candidates.extend(_add_verifier_before_aggregator(graph))

    if _count(failure_stats, ["critic_fail_without_refiner"]) > 0 or (
        "critic" in _roles(graph) and "refiner" not in _roles(graph)
    ):
        candidates.extend(_add_refiner_after_critic(graph))

    if _count(failure_stats, ["F5_REASONING_OR_CODE_ERROR"]) > 0:
        candidates.extend(_add_parallel_solver_or_coder(graph))

    if _count(failure_stats, ["F10_COST_OVER_BUDGET"]) > 0:
        candidates.extend(_remove_redundant_edge(graph))
        candidates.extend(_simplify_graph(graph))

    unique_valid: list[AgentGraph] = []
    seen = set()
    for candidate in candidates:
        signature = (tuple(sorted(candidate.nodes.keys())), tuple(candidate.edges), candidate.entry_node, candidate.exit_node)
        if signature in seen:
            continue
        if is_valid_graph(candidate, max_nodes=max_nodes, max_edges=max_edges):
            unique_valid.append(candidate)
            seen.add(signature)
    return unique_valid


def mutate_graph(graph: AgentGraph, operator: str) -> AgentGraph:
    operator_map = {
        "add_critic": _add_critic_after_solver_or_coder,
        "add_critic_after_solver": _add_critic_after_solver_or_coder,
        "add_verifier_before_aggregator": _add_verifier_before_aggregator,
        "add_refiner": _add_refiner_after_critic,
        "add_refiner_after_critic": _add_refiner_after_critic,
        "add_parallel_solver_or_coder": _add_parallel_solver_or_coder,
        "remove_redundant_edge": _remove_redundant_edge,
        "simplify_graph": _simplify_graph,
        "bypass_critic": _simplify_graph,
    }
    mutation_fn = operator_map.get(operator)
    if mutation_fn is None:
        return deepcopy(graph)
    mutated = mutation_fn(graph)
    return mutated[0] if mutated else deepcopy(graph)


def is_valid_graph(graph: AgentGraph, *, max_nodes: int, max_edges: int) -> bool:
    if not graph.entry_node or not graph.exit_node:
        return False
    if graph.entry_node not in graph.nodes or graph.exit_node not in graph.nodes:
        return False
    if len(graph.nodes) > max_nodes or len(graph.edges) > max_edges:
        return False
    if _has_cycle(graph):
        return False

    for node_id in graph.nodes:
        indegree = len(graph.predecessors(node_id))
        outdegree = len(graph.successors(node_id))
        if node_id != graph.entry_node and indegree == 0:
            return False
        if node_id != graph.exit_node and outdegree == 0:
            return False
    return True


def _add_critic_after_solver_or_coder(graph: AgentGraph) -> list[AgentGraph]:
    mutated_graphs: list[AgentGraph] = []
    for source_node in _target_nodes_by_role(graph, {"solver", "coder"}):
        children = graph.successors(source_node)
        if not children:
            continue
        critic_id = _next_available_node_id(graph, "critic")
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__add_critic_after_{source_node}"
        mutated.nodes[critic_id] = AgentNode(node_id=critic_id, role="critic", prompt_template="critic: {prompt}", config={})
        new_edges = []
        rewired = False
        for source, target in mutated.edges:
            if source == source_node and target in children and not rewired:
                new_edges.append((source, critic_id))
                new_edges.append((critic_id, target))
                rewired = True
            else:
                new_edges.append((source, target))
        mutated.edges = new_edges
        mutated_graphs.append(mutated)
    return mutated_graphs


def _add_verifier_before_aggregator(graph: AgentGraph) -> list[AgentGraph]:
    aggregator_ids = [node_id for node_id, node in graph.nodes.items() if node.role == "aggregator"]
    mutated_graphs: list[AgentGraph] = []
    for aggregator_id in aggregator_ids:
        if "verifier" in _roles(graph):
            continue
        parents = graph.predecessors(aggregator_id)
        if not parents:
            continue
        verifier_id = _next_available_node_id(graph, "verifier")
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__add_verifier_before_{aggregator_id}"
        mutated.nodes[verifier_id] = AgentNode(node_id=verifier_id, role="verifier", prompt_template="verifier: {prompt}", config={})
        parent = parents[-1]
        mutated.edges = [edge for edge in mutated.edges if edge != (parent, aggregator_id)]
        mutated.edges.append((parent, verifier_id))
        mutated.edges.append((verifier_id, aggregator_id))
        mutated_graphs.append(mutated)
    return mutated_graphs


def _add_refiner_after_critic(graph: AgentGraph) -> list[AgentGraph]:
    critic_ids = [node_id for node_id, node in graph.nodes.items() if node.role == "critic"]
    mutated_graphs: list[AgentGraph] = []
    for critic_id in critic_ids:
        if "refiner" in _roles(graph):
            continue
        children = graph.successors(critic_id)
        if not children:
            continue
        refiner_id = _next_available_node_id(graph, "refiner")
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__add_refiner_after_{critic_id}"
        mutated.nodes[refiner_id] = AgentNode(node_id=refiner_id, role="refiner", prompt_template="refiner: {prompt}", config={})
        child = children[0]
        mutated.edges = [edge for edge in mutated.edges if edge != (critic_id, child)]
        mutated.edges.append((critic_id, refiner_id))
        mutated.edges.append((refiner_id, child))
        mutated_graphs.append(mutated)
    return mutated_graphs


def _add_parallel_solver_or_coder(graph: AgentGraph) -> list[AgentGraph]:
    mutated_graphs: list[AgentGraph] = []
    for role in ("solver", "coder"):
        candidates = [node_id for node_id, node in graph.nodes.items() if node.role == role]
        aggregator_ids = [node_id for node_id, node in graph.nodes.items() if node.role == "aggregator"]
        if not candidates or not aggregator_ids:
            continue
        source_node = candidates[0]
        aggregator_id = aggregator_ids[0]
        planner_parents = graph.predecessors(source_node)
        parallel_id = _next_available_parallel_id(graph, role)
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__add_parallel_{parallel_id}"
        mutated.nodes[parallel_id] = AgentNode(node_id=parallel_id, role=role, prompt_template=f"{role}: {{prompt}}", config={})
        if planner_parents:
            mutated.edges.append((planner_parents[0], parallel_id))
        else:
            mutated.edges.append((graph.entry_node, parallel_id))
        mutated.edges.append((parallel_id, aggregator_id))
        mutated_graphs.append(mutated)
    return mutated_graphs


def _remove_redundant_edge(graph: AgentGraph) -> list[AgentGraph]:
    mutated_graphs: list[AgentGraph] = []
    for edge in list(graph.edges):
        source, target = edge
        if source == graph.entry_node or target == graph.exit_node:
            continue
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__remove_edge_{source}_{target}"
        mutated.edges = [existing for existing in mutated.edges if existing != edge]
        mutated_graphs.append(mutated)
    return mutated_graphs


def _simplify_graph(graph: AgentGraph) -> list[AgentGraph]:
    removable_roles = {"critic", "refiner"}
    removable_nodes = [node_id for node_id, node in graph.nodes.items() if node.role in removable_roles or _is_parallel_worker(node_id, node.role)]
    mutated_graphs: list[AgentGraph] = []
    for node_id in removable_nodes:
        if node_id in {graph.entry_node, graph.exit_node}:
            continue
        mutated = deepcopy(graph)
        mutated.graph_id = f"{graph.graph_id}__simplify_remove_{node_id}"
        parents = mutated.predecessors(node_id)
        children = mutated.successors(node_id)
        mutated.edges = [edge for edge in mutated.edges if node_id not in edge]
        for parent in parents:
            for child in children:
                if parent != child and (parent, child) not in mutated.edges:
                    mutated.edges.append((parent, child))
        mutated.nodes.pop(node_id, None)
        mutated_graphs.append(mutated)
    return mutated_graphs


def _count(failure_stats: dict[str, int], keys: Iterable[str]) -> int:
    return sum(int(failure_stats.get(key, 0)) for key in keys)


def _roles(graph: AgentGraph) -> set[str]:
    return {node.role for node in graph.nodes.values()}


def _target_nodes_by_role(graph: AgentGraph, roles: set[str]) -> list[str]:
    return [node_id for node_id, node in graph.nodes.items() if node.role in roles]


def _next_available_node_id(graph: AgentGraph, role: str) -> str:
    if role not in graph.nodes:
        return role
    index = 2
    while f"{role}_{index}" in graph.nodes:
        index += 1
    return f"{role}_{index}"


def _next_available_parallel_id(graph: AgentGraph, role: str) -> str:
    index = 1
    while f"{role}_{index}" in graph.nodes:
        index += 1
    return f"{role}_{index}"


def _is_parallel_worker(node_id: str, role: str) -> bool:
    return node_id.startswith(f"{role}_")


def _has_cycle(graph: AgentGraph) -> bool:
    visited: set[str] = set()
    active: set[str] = set()

    def dfs(node_id: str) -> bool:
        if node_id in active:
            return True
        if node_id in visited:
            return False
        visited.add(node_id)
        active.add(node_id)
        for successor in graph.successors(node_id):
            if dfs(successor):
                return True
        active.remove(node_id)
        return False

    for node_id in graph.nodes:
        if dfs(node_id):
            return True
    return False
