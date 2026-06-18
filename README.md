# Alpha Research Agents

A multi-agent system for systematic alpha hypothesis generation, testing, and validation. Specialized LLM agents collaborate through a structured research pipeline — each with a distinct role, shared context, and access to quantitative tools.

## Motivation

Alpha research is a multi-disciplinary process: generating hypotheses requires creativity, evaluating them requires literature knowledge, testing requires quantitative rigor, and validating requires adversarial skepticism. No single prompt or model excels at all of these simultaneously.

This system decomposes the research process into specialized agents that communicate through a shared context, enabling each to focus on its strength while building on the others' outputs.

## Architecture

```
                        Research Query
                             │
                             ▼
  ┌─────────────────────────────────────────────────────────┐
  │                     Orchestrator                         │
  │  Manages agent lifecycle, shared context, tool routing   │
  └─────────────────────────────────────────────────────────┘
       │           │            │           │           │
       ▼           ▼            ▼           ▼           ▼
  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐
  │Hypothesis│ │Literature│ │  Quant  │ │ Critic  │ │Synthesis│
  │Generator │ │ Reviewer │ │ Analyst │ │         │ │         │
  │          │ │          │ │         │ │         │ │         │
  │ Creative │ │ Academic │ │Empirical│ │Adversar-│ │ Final   │
  │ ideation │ │ grounding│ │ testing │ │  ial    │ │ report  │
  └─────────┘ └─────────┘ └────┬────┘ └─────────┘ └─────────┘
                                │
                    ┌───────────┼───────────┐
                    ▼           ▼           ▼
              ┌──────────┐┌──────────┐┌──────────┐
              │  Market  ││ Screener ││Statistics│
              │  Data    ││          ││          │
              └──────────┘└──────────┘└──────────┘
                         Tool Layer
```

## Agent Roles

| Agent | Role | Temperature | Purpose |
|-------|------|-------------|---------|
| **HypothesisAgent** | Generator | 0.8 | Generate diverse, testable alpha hypotheses with economic rationale |
| **LiteratureAgent** | Reviewer | 0.5 | Evaluate novelty against published anomalies, assess out-of-sample evidence |
| **QuantAgent** | Analyst | 0.3 | Design backtests, compute statistics, evaluate significance |
| **CriticAgent** | Adversary | 0.3 | Challenge assumptions, identify biases, rate credibility |
| **SynthesizerAgent** | Director | 0.4 | Integrate findings, rank surviving ideas, propose implementation roadmap |

## Tool System

Agents interact with quantitative tools through a typed registry with OpenAI-compatible function calling schemas.

| Tool | Description |
|------|-------------|
| `MarketDataTool` | Fetch historical OHLCV data (yfinance or synthetic fallback) |
| `ScreenerTool` | Cross-sectional screening by momentum, volatility, or mean reversion |
| `StatisticsTool` | T-tests, autocorrelation, normality tests, summary statistics |

Tools are extensible — implement `BaseTool` with `execute()` and `parameters_schema()` to add custom tools.

## Installation

```bash
git clone https://github.com/SWShawnKim/alpha-research-agents.git
cd alpha-research-agents
pip install -e ".[dev]"
```

For data tools:
```bash
pip install -e ".[data]"
```

## Quick Start

### Python API

```python
from ara.workflows.alpha_discovery import AlphaDiscoveryWorkflow
from ara.tools.market_data import MarketDataTool
from ara.tools.screener import ScreenerTool
from ara.tools.statistics import StatisticsTool
from ara.core.tool_registry import ToolRegistry

# Set up tools
tools = ToolRegistry()
tools.register(MarketDataTool())
tools.register(ScreenerTool())
tools.register(StatisticsTool())

# Run the discovery pipeline
workflow = AlphaDiscoveryWorkflow(tools=tools)
session = workflow.run("Cross-sectional momentum anomalies in crypto perpetual futures")

# Access results
for finding in session.shared_context:
    print(f"[{finding['stage']}] {finding['agent']}: {finding['response'][:200]}...")

print("\n--- Final Report ---")
print(session.final_report)
```

### YAML Configuration

```yaml
# configs/alpha_discovery.yaml
name: alpha_discovery
provider: openai

agents:
  - name: hypothesis
    role: hypothesis_generator
    model: gpt-4o
    temperature: 0.8

  - name: quant
    role: quantitative_analyst
    model: gpt-4o
    temperature: 0.3
    tools: [market_data, screener, statistics]

  - name: critic
    role: critic
    model: gpt-4o
    temperature: 0.3

tools:
  - name: market_data
    module: ara.tools.market_data
    class_name: MarketDataTool
```

### Custom Agents

```python
from ara.agents.base import BaseAgent

class SentimentAgent(BaseAgent):
    def build_prompt(self, query, context):
        return f"Analyze market sentiment for: {query}"
```

### Custom Tools

```python
from ara.tools.base import BaseTool, ToolResult

class FREDTool(BaseTool):
    name = "fred"
    description = "Fetch macroeconomic data from FRED"

    def execute(self, series_id, **kwargs):
        # fetch from FRED API
        return ToolResult(success=True, data={...})

    def parameters_schema(self):
        return {
            "type": "object",
            "properties": {
                "series_id": {"type": "string", "description": "FRED series ID"},
            },
            "required": ["series_id"],
        }
```

## Testing

```bash
pytest tests/ -v
```

45 tests covering: config validation, message serialization, tool execution, tool registry, agent initialization, prompt construction, and workflow structure.

## Project Structure

```
ara/
├── core/
│   ├── config.py          # Pydantic config schemas (agent, tool, workflow)
│   ├── llm.py             # LLM client (OpenAI + Anthropic)
│   ├── message.py         # Message model with API serialization
│   ├── orchestrator.py    # Multi-agent orchestrator with shared context
│   └── tool_registry.py   # Dynamic tool resolution and execution
├── agents/
│   ├── base.py            # BaseAgent ABC
│   ├── hypothesis.py      # Alpha hypothesis generation
│   ├── literature.py      # Academic literature review
│   ├── quant.py           # Quantitative analysis + tool use
│   ├── critic.py          # Adversarial critique
│   └── synthesizer.py     # Research synthesis
├── tools/
│   ├── base.py            # BaseTool ABC with OpenAI schema generation
│   ├── market_data.py     # Historical price data (yfinance + synthetic)
│   ├── screener.py        # Cross-sectional asset screening
│   └── statistics.py      # Statistical tests (t-test, ACF, normality)
└── workflows/
    ├── base.py            # BaseWorkflow ABC
    └── alpha_discovery.py # 5-stage discovery pipeline
tests/
├── test_config.py         # Config validation
├── test_message.py        # Message serialization
├── test_tools.py          # Tool execution and schemas
├── test_tool_registry.py  # Registry operations
├── test_agents.py         # Agent initialization and prompts
└── test_workflow.py       # Workflow structure
configs/
└── alpha_discovery.yaml   # Example research config
```

## Supported LLM Providers

| Provider | Models | Status |
|----------|--------|--------|
| OpenAI | GPT-4o, GPT-4-turbo | Supported |
| Anthropic | Claude Opus, Sonnet | Supported |

Set `provider: "anthropic"` in config and export `ANTHROPIC_API_KEY`.

## License

MIT
