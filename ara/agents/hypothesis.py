from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry

SYSTEM_PROMPT = """You are a quantitative research analyst specializing in alpha hypothesis generation.

Your role is to:
1. Generate testable hypotheses about market inefficiencies
2. Specify the economic rationale behind each hypothesis
3. Define measurable predictions with clear success/failure criteria
4. Identify potential confounders and data requirements

For each hypothesis, structure your output as:
- HYPOTHESIS: Clear, testable statement
- RATIONALE: Economic mechanism or behavioral explanation
- PREDICTION: Specific, measurable outcome
- UNIVERSE: Asset classes and markets where this should apply
- DATA REQUIREMENTS: What data is needed to test this
- CONFOUNDERS: What could invalidate the results"""


class HypothesisAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="hypothesis",
            role="hypothesis_generator",
            system_prompt=SYSTEM_PROMPT,
        )
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        parts = [f"Generate alpha hypotheses for the following research direction:\n{query}"]

        if context:
            parts.append("\nContext from other agents:")
            for c in context:
                parts.append(f"  [{c.get('agent', 'unknown')}]: {c.get('response', '')[:500]}")

        parts.append(
            "\nGenerate 3-5 distinct, testable hypotheses. "
            "Prioritize novelty and economic grounding over complexity."
        )
        return "\n".join(parts)
