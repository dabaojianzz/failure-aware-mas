from famas.core.schemas import AgentGraph, AgentNode, ExecutionTrace, FailureRecord, TaskExample
from famas.evaluation.metrics import TaskExecutionResult
from famas.search.beam_search import FailureAwareBeamSearch


def make_graph(graph_id: str, *, variant: str = "base") -> AgentGraph:
    edges = [("planner", "solver"), ("solver", "aggregator")]
    if variant == "with_verifier":
        edges = [("planner", "solver"), ("solver", "verifier"), ("verifier", "aggregator")]
    return AgentGraph(
        graph_id=graph_id,
        nodes={
            "planner": AgentNode("planner", "planner", "planner: {prompt}", {}),
            "solver": AgentNode("solver", "solver", "solver: {prompt}", {}),
            **({"verifier": AgentNode("verifier", "verifier", "verifier: {prompt}", {})} if variant == "with_verifier" else {}),
            "aggregator": AgentNode("aggregator", "aggregator", "aggregator: {prompt}", {}),
        },
        edges=edges,
        entry_node="planner",
        exit_node="aggregator",
    )


class StubGraphRunner:
    def run(self, *, task: TaskExample, graph: AgentGraph) -> ExecutionTrace:
        final_answer = "5" if "good" in graph.graph_id else "4"
        return ExecutionTrace(
            task_id=task.task_id,
            graph_id=graph.graph_id,
            node_outputs={},
            edge_messages=[],
            final_output={"final_answer": final_answer},
            failures=[],
            metrics={"task_type": task.task_type, "total_tokens": 10 if "good" in graph.graph_id else 20},
        )


class StubEvaluator:
    def evaluate(self, task: TaskExample, trace: ExecutionTrace) -> TaskExecutionResult:
        success = trace.final_output["final_answer"] == "5"
        return TaskExecutionResult(
            task_id=task.task_id,
            task_type=task.task_type,
            success=success,
            score=1.0 if success else 0.0,
            predicted=trace.final_output["final_answer"],
            reference=task.answer or "",
            verifier_output={"match": success},
            failure_types=[],
            total_tokens=trace.metrics.get("total_tokens", 0),
        )


class StubFailureDetector:
    def detect(self, *, trace: ExecutionTrace, task_result: TaskExecutionResult) -> list[FailureRecord]:
        if task_result.success:
            return []
        return [
            FailureRecord(
                failure_id=f"{trace.task_id}:{trace.graph_id}:1",
                node_id="solver",
                edge=None,
                failure_type="F5_REASONING_OR_CODE_ERROR",
                severity="high",
                description="wrong answer",
                evidence={},
            )
        ]


def test_failure_aware_beam_search_returns_best_graph_and_history() -> None:
    initial_graphs = [make_graph("bad_graph"), make_graph("good_graph", variant="with_verifier")]
    tasks = [TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})]
    search = FailureAwareBeamSearch(
        beam_size=2,
        max_rounds=1,
        lambda_cost=0.01,
        mu_failure=0.5,
    )

    result = search.search(
        initial_graphs=initial_graphs,
        search_tasks=tasks,
        evaluator=StubEvaluator(),
        graph_runner=StubGraphRunner(),
        failure_detector=StubFailureDetector(),
    )

    assert result.best_graph.graph_id == "good_graph"
    assert len(result.search_history) == 1
    assert result.search_history[0]["round"] == 1
    assert result.search_history[0]["selected_graph_ids"][0] == "good_graph"


def test_failure_aware_beam_search_generates_mutated_candidates_from_failures() -> None:
    initial_graphs = [make_graph("bad_graph")]
    tasks = [TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})]
    search = FailureAwareBeamSearch(
        beam_size=3,
        max_rounds=1,
        lambda_cost=0.0,
        mu_failure=0.1,
    )

    result = search.search(
        initial_graphs=initial_graphs,
        search_tasks=tasks,
        evaluator=StubEvaluator(),
        graph_runner=StubGraphRunner(),
        failure_detector=StubFailureDetector(),
    )

    assert any("__add_critic_after_" in entry["graph_id"] for entry in result.search_history[0]["evaluated_graphs"])


def test_failure_aware_beam_search_deduplicates_graphs() -> None:
    initial_graphs = [make_graph("good_graph"), make_graph("good_graph")]
    tasks = [TaskExample(task_id="t1", task_type="math", prompt="2+3=?", answer="5", tests=None, metadata={})]
    search = FailureAwareBeamSearch(
        beam_size=2,
        max_rounds=1,
        lambda_cost=0.0,
        mu_failure=0.0,
    )

    result = search.search(
        initial_graphs=initial_graphs,
        search_tasks=tasks,
        evaluator=StubEvaluator(),
        graph_runner=StubGraphRunner(),
        failure_detector=StubFailureDetector(),
    )

    assert len(result.search_history[0]["selected_graph_ids"]) == 1
