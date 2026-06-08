from famas.evaluation.metrics import BatchMetrics, TaskExecutionResult, aggregate_task_results


def test_aggregate_metrics_computes_accuracy_and_cost() -> None:
    results = [
        TaskExecutionResult(
            task_id="1",
            task_type="math",
            success=True,
            score=1.0,
            predicted="5",
            reference="5",
            verifier_output={"match": True},
            failure_types=[],
            total_tokens=100,
        ),
        TaskExecutionResult(
            task_id="2",
            task_type="code",
            success=False,
            score=0.0,
            predicted="def f(): pass",
            reference="tests",
            verifier_output={"passed": False},
            failure_types=["verification_failure"],
            total_tokens=50,
        ),
    ]

    metrics = aggregate_task_results(results)

    assert isinstance(metrics, BatchMetrics)
    assert metrics.total_tasks == 2
    assert metrics.success_rate == 0.5
    assert metrics.average_score == 0.5
    assert metrics.average_tokens == 75.0
    assert metrics.failure_rate == 0.5
