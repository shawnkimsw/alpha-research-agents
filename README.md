# Alpha Research Agents

Fully autonomous multi-agent system for systematic alpha research. Specialized LLM agents collaborate through a structured pipeline — generating hypotheses, reviewing literature via RAG, writing signal code, optimizing parameters, backtesting, and iterating until convergence criteria are met. No human intervention required.

## Motivation

Alpha research is a multi-disciplinary process: generating hypotheses requires creativity, evaluating them requires literature knowledge, implementing signals requires quantitative engineering, and validating requires adversarial skepticism. No single prompt or model excels at all of these simultaneously.

This system decomposes the research process into specialized agents that communicate through shared context, with a self-healing convergence loop that automatically iterates when quantitative gates are not met.

## Architecture

```
                    Research Query
                         │
                         ▼
    ┌───────────────────────────────────────────────────────┐
    │                  Research Loop                         │
    │   Autonomous iteration until convergence criteria met  │
    └───────────────────────────────────────────────────────┘
         │          │          │          │          │
         ▼          ▼          ▼          ▼          ▼
    ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
    │Hypothe-│ │Literat-│ │Code    │ │Critic  │ │Synthe- │
    │sis     │ │ure     │ │Gen     │ │        │ │sizer   │
    │Agent   │ │Agent   │ │Agent   │ │Agent   │ │Agent   │
    └────────┘ └────────┘ └───┬────┘ └────────┘ └────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
        ┌──────────┐   ┌──────────┐   ┌──────────┐
        │  Code    │   │   HPO    │   │ Backtest │
        │Validator │   │ Engine   │   │ Runner   │
        └──────────┘   └──────────┘   └──────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │  Convergence     │
                    │  Criteria Gate   │──── Pass ──▶ Output
                    └──────────────────┘
                              │
                           Fail
                              │
                              ▼
                    ┌──────────────────┐
                    │  Critic Feedback  │──▶ Next Iteration
                    └──────────────────┘
```

## Research Loop

The core of the system is the autonomous research loop:

1. **Hypothesis Generation** — LLM agent generates testable alpha hypotheses with economic rationale
2. **Literature Review** — RAG-powered agent evaluates novelty against published anomalies
3. **Code Generation** — Agent writes BaseFactor/BaseSignal code conforming to the research framework contract
4. **Code Validation** — Syntax, structure, safety, and runtime checks on generated code
5. **HPO** — Optuna-based hyperparameter optimization (TPE sampler, early stopping, IC-IR objective)
6. **Backtesting** — Vectorized backtest or delegation to external research framework
7. **Convergence Check** — Quantitative gates (Sharpe > 0.5, IC t-stat > 2.0, IC-IR > 0.3, max drawdown, turnover)
8. **Critic Feedback** — If not converged, adversarial critique feeds back as context for the next iteration

The loop continues until all convergence criteria are met or the maximum iteration count is reached.

## Agent Roles

| Agent | Role | Temperature | Purpose |
|-------|------|-------------|---------|
| **HypothesisAgent** | Generator | 0.7 | Generate diverse, testable alpha hypotheses with economic rationale |
| **LiteratureAgent** | Reviewer | 0.5 | Evaluate novelty against published anomalies via paper RAG |
| **CodeGenAgent** | Developer | 0.2 | Write production-grade signal code (BaseFactor/BaseSignal contract) |
| **CriticAgent** | Adversary | 0.3 | Challenge assumptions, identify biases, rate credibility |
| **SynthesizerAgent** | Director | 0.4 | Integrate findings, rank surviving ideas, propose implementation |

## Engine Layer

| Component | Description |
|-----------|-------------|
| `BaseFactor` / `BaseSignal` | Contract for factor computation and signal generation with lookahead prevention |
| `CodeValidator` | 5-stage validation: syntax → structure → safety → import → runtime |
| `HPOEngine` | Optuna wrapper with TPE sampler, early stopping, categorical search spaces |
| `BacktestRunner` | Interface to external research framework or standalone vectorized backtest |
| `ConvergenceCriteria` | Quantitative gates with structured feedback for self-healing iteration |

## Tool System

| Tool | Description |
|------|-------------|
| `RetrievalTool` | Paper ingestion and semantic search via vector store (cosine similarity) |

Tools are extensible — implement `BaseTool` with `execute()` and `parameters_schema()` to add custom tools.

## Installation

```bash
git clone https://github.com/SWShawnKim/alpha-research-agents.git
cd alpha-research-agents
pip install -e ".[dev]"
```

## Quick Start

### CLI

```bash
# Run autonomous research loop
ara "Cross-sectional momentum anomalies in crypto perpetual futures" \
    --max-iterations 10 \
    --config examples/research_loop.yaml \
    --output outputs/

# With external research framework
ara "Volatility clustering alpha" \
    --framework-path /path/to/research-framework \
    --max-iterations 5
```

### Python API

```python
from ara.workflows.research_loop import ResearchLoop
from ara.core.config import AgentConfig, ResearchConfig, WorkflowConfig
from ara.engine.criteria import ConvergenceCriteria
from ara.engine.hpo import HPOConfig

config = ResearchConfig(
    name="momentum_research",
    agents=[
        AgentConfig(name="hypothesis", role="hypothesis_generator"),
        AgentConfig(name="literature", role="literature_reviewer"),
        AgentConfig(name="codegen", role="code_generator", temperature=0.2),
        AgentConfig(name="critic", role="critic", temperature=0.3),
    ],
    workflow=WorkflowConfig(name="research_loop"),
)

criteria = ConvergenceCriteria(
    min_sharpe=0.5,
    min_ic_tstat=2.0,
    min_ic_ir=0.3,
    max_drawdown=-0.3,
)

hpo_config = HPOConfig(
    search_space={
        "lookback": [5, 10, 20, 40, 60],
        "decay": [0.9, 0.95, 0.97, 0.99],
        "max_weight": [0.02, 0.05, 0.1],
    },
    n_trials=100,
    objective="ic_ir",
)

loop = ResearchLoop(
    config=config,
    max_iterations=10,
    convergence_criteria=criteria,
    hpo_config=hpo_config,
    framework_path="/path/to/research-framework",  # optional
)

# Runs autonomously until convergence or max iterations
result = loop.run_loop("Cross-sectional momentum in crypto futures")
print(result.summary())
```

### YAML Configuration

```yaml
name: momentum_research
provider: openai

agents:
  - name: hypothesis
    role: hypothesis_generator
    model: gpt-4o
    temperature: 0.7

  - name: codegen
    role: code_generator
    model: gpt-4o
    temperature: 0.2

engine:
  max_iterations: 10
  convergence:
    min_sharpe: 0.5
    min_ic_tstat: 2.0
    min_ic_ir: 0.3
  hpo:
    search_space:
      lookback: [5, 10, 20, 40, 60]
    n_trials: 100
    objective: ic_ir
```

See `examples/research_loop.yaml` for a complete configuration.

## Testing

```bash
pytest tests/ -v
```

122 tests covering: config validation, message serialization, tool execution, agent initialization, prompt construction, code validation, convergence criteria, HPO engine, backtest runner, and the autonomous research loop.

## Project Structure

```
ara/
├── core/
│   ├── config.py          # Pydantic config (agent, tool, workflow, engine, convergence, HPO)
│   ├── llm.py             # LLM client (OpenAI + Anthropic)
│   ├── message.py         # Message model with API serialization
│   ├── orchestrator.py    # Multi-agent orchestrator with shared context
│   ├── output.py          # Session persistence (metadata, findings, reports)
│   ├── parallel.py        # Parallel agent execution
│   ├── loader.py          # YAML config loader
│   └── tool_registry.py   # Dynamic tool resolution and execution
├── agents/
│   ├── base.py            # BaseAgent ABC
│   ├── hypothesis.py      # Alpha hypothesis generation
│   ├── literature.py      # Academic literature review via RAG
│   ├── codegen.py         # Signal/factor code generation
│   ├── critic.py          # Adversarial critique with convergence feedback
│   └── synthesizer.py     # Research synthesis
├── engine/
│   ├── signal.py          # BaseFactor/BaseSignal contract, SignalOutput
│   ├── validator.py       # 5-stage code validation pipeline
│   ├── hpo.py             # Optuna HPO engine (TPE, early stopping)
│   ├── backtest.py        # BacktestRunner (framework interface + standalone)
│   └── criteria.py        # Convergence criteria and feedback generation
├── prompts/
│   ├── hypothesis.py      # Hypothesis generation prompts
│   ├── literature.py      # Literature review prompts
│   ├── codegen.py         # Code generation prompts (BaseFactor/BaseSignal contract)
│   ├── critic.py          # Adversarial critique prompts
│   └── synthesizer.py     # Synthesis prompts
├── tools/
│   ├── base.py            # BaseTool ABC with OpenAI schema generation
│   └── retrieval.py       # Paper RAG (VectorStore, EmbeddingClient)
├── workflows/
│   ├── base.py            # BaseWorkflow ABC
│   └── research_loop.py   # Autonomous research loop (core of the system)
└── cli.py                 # CLI entry point
tests/                     # 122 tests
examples/
└── research_loop.yaml     # Example full configuration
```

## Convergence Criteria

The system uses quantitative gates to determine signal viability:

| Metric | Default Threshold | Description |
|--------|-------------------|-------------|
| Sharpe Ratio | ≥ 0.5 | Risk-adjusted return |
| IC t-statistic | ≥ 2.0 | Statistical significance of information coefficient |
| IC-IR | ≥ 0.3 | Information coefficient information ratio |
| Max Drawdown | ≥ -0.3 | Maximum peak-to-trough decline |
| IC Hit Rate | ≥ 0.52 | Fraction of periods with positive IC |
| Turnover | ≤ 5.0 | Annual portfolio turnover |
| Period Sharpe | ≥ 0.0 | All sub-periods must have non-negative Sharpe |

All thresholds are configurable. When criteria are not met, the system generates structured feedback identifying which gates failed and why, feeding this back to the next iteration's agents.

## Supported LLM Providers

| Provider | Models | Status |
|----------|--------|--------|
| OpenAI | GPT-4o, GPT-4-turbo | Supported |
| Anthropic | Claude Opus, Sonnet | Supported |

Set `provider: "anthropic"` in config and export `ANTHROPIC_API_KEY`.

## License

MIT
