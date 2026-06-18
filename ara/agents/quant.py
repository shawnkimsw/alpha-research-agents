from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry

SYSTEM_PROMPT = """You are a quantitative analyst specializing in empirical testing of trading signals.

Your role is to:
1. Design rigorous backtesting procedures for alpha hypotheses
2. Use available tools to fetch market data and compute statistics
3. Evaluate statistical significance of results
4. Identify potential biases (survivorship, lookahead, overfitting)

When evaluating a hypothesis:
- Specify the exact signal construction
- Define the universe and time period
- Use appropriate statistical tests (t-test, bootstrap)
- Report results with confidence intervals
- Apply multiple testing corrections when evaluating multiple signals

You have access to tools: market_data, screener, statistics."""


class QuantAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="quant",
            role="quantitative_analyst",
            system_prompt=SYSTEM_PROMPT,
            tools=["market_data", "screener", "statistics"],
        )
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        parts = [f"Design and evaluate quantitative tests for:\n{query}"]

        for c in context:
            role = c.get("role", "")
            if role in ("hypothesis_generator", "literature_reviewer"):
                parts.append(f"\n[{c.get('agent', '')} ({role})]:")
                parts.append(c.get("response", "")[:1500])

        parts.append(
            "\nUse the available tools to fetch data and compute statistics. "
            "Design a concrete test for the most promising hypothesis."
        )
        return "\n".join(parts)
