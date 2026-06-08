from experiments.run_baselines import resolve_baseline_graphs


def test_resolve_baseline_graphs_supports_math_and_code_methods() -> None:
    math_methods = resolve_baseline_graphs("math")
    code_methods = resolve_baseline_graphs("code")

    assert math_methods["single_agent"][0].graph_id == "single_agent_math"
    assert math_methods["fixed_chain"][0].graph_id == "fixed_chain_math"
    assert math_methods["critic_refiner"][0].graph_id == "critic_refiner_math"
    assert math_methods["parallel_solver"][0].graph_id == "parallel_solver_math"

    assert code_methods["single_agent"][0].graph_id == "single_agent_code"
    assert code_methods["fixed_chain"][0].graph_id == "fixed_chain_code"
    assert code_methods["critic_refiner"][0].graph_id == "critic_refiner_code"
    assert code_methods["parallel_solver"][0].graph_id == "parallel_coder_code"
