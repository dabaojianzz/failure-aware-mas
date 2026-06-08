# Failure-Aware MAS

一个面向论文实验的 Python 研究框架，用于研究“面向数学推理和代码生成任务的失败感知大模型多智能体协作图搜索方法”。

## 1. 项目目标

本项目的目标不是做聊天式多智能体 demo，而是做可复现、可自动评测、可扩展 baseline 的论文实验框架。当前版本优先保证：

- 结构化 `ExecutionTrace`
- 自动化任务评测
- 中间失败类型统计
- 稳定结果落盘
- 基于协作图的 baseline 与搜索扩展

研究问题包括：

- 如何将多智能体系统表示为有向图 `G=(V,E)`
- 如何记录完整执行轨迹，而不仅是最终答案
- 如何从 trace 中识别中间失败
- 如何用失败统计驱动协作图变异与搜索
- 如何在效果、失败率和 token 成本之间寻找更优结构

## 2. 方法简介

框架将多智能体系统建模为 `AgentGraph`：

- 节点 `V` 表示不同角色的 Agent，例如 `Planner`、`Solver`、`Coder`、`Critic`、`Verifier`、`Refiner`、`Aggregator`
- 边 `E` 表示 Agent 之间的信息传递
- `GraphRunner` 按拓扑顺序执行图，并生成完整 `ExecutionTrace`
- `FailureDetector` 基于规则从 trace 中识别中间失败
- `graph_mutation` 根据失败统计生成候选新图
- `FailureAwareBeamSearch` 在效果、成本、失败数之间进行搜索

当前已实现的失败类型：

- `F1_FORMAT_ERROR`
- `F2_TASK_DECOMPOSITION_MISSING`
- `F3_TASK_DECOMPOSITION_REDUNDANT`
- `F4_EXECUTION_ERROR`
- `F5_REASONING_OR_CODE_ERROR`
- `F6_ROLE_DEVIATION`
- `F7_INTER_AGENT_CONFLICT`
- `F8_INFORMATION_LOSS`
- `F9_VERIFICATION_MISS`
- `F10_COST_OVER_BUDGET`

搜索目标函数：

```text
objective = avg_score - lambda_cost * avg_cost - mu_failure * avg_failure
```

## 3. 项目目录

```text
failure_aware_mas/
├── README.md
├── requirements.txt
├── configs/
│   ├── gsm8k.yaml
│   ├── mbpp.yaml
│   └── search.yaml
├── data/
│   ├── gsm8k_sample.jsonl
│   └── mbpp_sample.jsonl
├── famas/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── schemas.py
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base_client.py
│   │   ├── mock_client.py
│   │   └── openai_client.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py
│   │   ├── planner.py
│   │   ├── solver.py
│   │   ├── coder.py
│   │   ├── critic.py
│   │   ├── verifier.py
│   │   ├── refiner.py
│   │   └── aggregator.py
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── agent_graph.py
│   │   ├── graph_runner.py
│   │   ├── graph_templates.py
│   │   └── graph_mutation.py
│   ├── tasks/
│   │   ├── __init__.py
│   │   ├── base_task.py
│   │   ├── gsm8k_task.py
│   │   └── mbpp_task.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── failure_detector.py
│   │   ├── metrics.py
│   │   ├── code_runner.py
│   │   ├── gsm8k_task_evaluator.py
│   │   ├── mbpp_task_evaluator.py
│   │   └── result_analyzer.py
│   ├── search/
│   │   ├── __init__.py
│   │   ├── beam_search.py
│   │   └── objective.py
│   └── utils/
│       ├── __init__.py
│       ├── config_utils.py
│       ├── json_utils.py
│       ├── logging_utils.py
│       ├── manifest_utils.py
│       └── token_counter.py
├── experiments/
│   ├── run_baselines.py
│   ├── run_search.py
│   ├── run_single_task.py
│   └── analyze_results.py
└── tests/
    ├── test_agents.py
    ├── test_code_runner.py
    ├── test_config_utils.py
    ├── test_core_schemas.py
    ├── test_failure_aware_beam_search.py
    ├── test_failure_detector.py
    ├── test_graph_mutation.py
    ├── test_graph_runner.py
    ├── test_graph_templates.py
    ├── test_gsm8k_task_evaluator.py
    ├── test_json_serialization.py
    ├── test_manifest_utils.py
    ├── test_metrics.py
    └── test_run_baselines.py
```

## 4. 安装方式

环境要求：

- Python `3.10+`
- 推荐 Python `3.12`

安装依赖：

```bash
pip install -r requirements.txt
```

如果使用 Conda：

```bash
conda create -n famas python=3.12 -y
conda activate famas
pip install -r requirements.txt
```

运行测试：

```bash
python -m pytest tests -q
```

## 5. 如何运行单任务

数学任务示例：

```bash
python experiments/run_single_task.py --config configs/gsm8k.yaml --graph fixed_chain_math
```

代码任务示例：

```bash
python experiments/run_single_task.py --config configs/mbpp.yaml --graph fixed_chain_code
```

常用图模板：

- `single_agent_math`
- `single_agent_code`
- `fixed_chain_math`
- `fixed_chain_code`
- `critic_refiner_math`
- `critic_refiner_code`
- `parallel_solver_math`
- `parallel_coder_code`

## 6. 如何运行 baseline

当前 `experiments/run_baselines.py` 支持：

1. `single_agent`
2. `fixed_chain`
3. `critic_refiner`
4. `parallel_solver`
5. `random_graph_search`
6. `score_only_beam_search`
7. `failure_aware_beam_search`

数学 baseline：

```bash
python experiments/run_baselines.py --config configs/gsm8k.yaml
```

代码 baseline：

```bash
python experiments/run_baselines.py --config configs/mbpp.yaml
```

## 7. 如何运行 failure-aware graph search

```bash
python experiments/run_search.py --task-config configs/gsm8k.yaml --search-config configs/search.yaml
```

或：

```bash
python experiments/run_search.py --task-config configs/mbpp.yaml --search-config configs/search.yaml
```

搜索流程：

1. 在 `search_tasks` 上评估 beam 中每个图
2. 计算平均得分、平均成本、平均失败数
3. 根据失败统计生成新图
4. 去重并保留目标函数最高的前 `beam_size` 个图
5. 保存搜索历史与最优图

## 8. 如何查看 outputs

运行实验后，结果默认保存在 `outputs/` 下。当前推荐优先查看：

- `outputs/manifest.json`

它会作为统一实验清单，记录每一次：

- 单任务运行
- baseline 运行
- graph search 运行

每条 `run record` 包含：

- `run_id`
- `run_type`
- `task_type`
- `task_name`
- `timestamp`
- `seed`
- `config`
- `artifacts`
- `summary`

常见输出文件还包括：

- `outputs/results_math.csv`
- `outputs/results_code.csv`
- `outputs/traces/{method}/{task_id}.json`
- `outputs/search_*.json`
- `outputs/single_task_*.json`

查看 manifest 摘要：

```bash
python experiments/analyze_results.py --input outputs/manifest.json --mode manifest
```

兼容旧版结果 JSON：

```bash
python experiments/analyze_results.py --input outputs/gsm8k_sample/baselines_gsm8k_sample.json --mode legacy
```

## 9. 如何扩展新的 Agent

推荐步骤：

1. 在 `famas/agents/` 下新建 Agent，继承 `BaseAgent`
2. 实现 `build_prompt()`，必要时实现 `postprocess()`
3. 保持输出为结构化 JSON
4. 将新 Agent 接入图模板或实验脚本中的 registry
5. 如引入新失败模式，同步扩展 `famas/evaluation/failure_detector.py`

示例：

```python
from famas.agents.base_agent import BaseAgent


class MyAgent(BaseAgent):
    role = "my_agent"

    def build_prompt(self, task, context):
        return "..."
```

## 10. 如何接入真实 LLM API

当前默认使用 `MockLLMClient` 跑通实验链路。后续接入真实模型时，建议只在 `famas/llm/` 层扩展。

推荐步骤：

1. 实现新的 client，例如 `OpenAIClient`、`QwenClient`、`DeepSeekClient`
2. 继承统一 `BaseLLMClient` 接口
3. 保持返回：
   - `raw_text`
   - 结构化 JSON 内容
   - token 使用统计
   - 调用错误信息
4. 在配置中切换 provider

示例配置：

```yaml
llm:
  provider: "openai"
  model: "gpt-4.1-mini"
  temperature: 0.2
  max_tokens: 1024
```

## 11. 当前限制

当前版本是研究原型，主要限制包括：

1. `MockLLMClient` 仍是启发式模拟，不代表真实大模型行为
2. `CodeRunner` 使用 `subprocess + timeout`，只是原型级受限执行，不是强安全沙箱
3. `FailureDetector` 当前是规则驱动版本，暂未接入 `LLM Judge`
4. 图的“并行”当前主要体现在结构层，默认执行仍是顺序拓扑执行
5. `graph_mutation` 目前是规则式变异，还没有学习型结构搜索策略
6. 示例数据集很小，主要用于冒烟测试和原型验证，不适合作为正式论文结论
7. 数学评测当前使用 `extract_final_number` 做简单答案比对，不覆盖复杂表达式等价性
8. 运行环境如果限制 `outputs/` 写入，会影响真实脚本落盘，但不影响框架内部逻辑与测试

## 附：推荐起步命令

```bash
python -m pytest tests -q
python experiments/run_single_task.py --config configs/gsm8k.yaml --graph fixed_chain_math
python experiments/run_single_task.py --config configs/mbpp.yaml --graph fixed_chain_code
python experiments/run_baselines.py --config configs/gsm8k.yaml
python experiments/run_search.py --task-config configs/gsm8k.yaml --search-config configs/search.yaml
python experiments/analyze_results.py --input outputs/manifest.json --mode manifest
```
