from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry

SYSTEM_PROMPT = """You are a skeptical senior researcher whose job is to find flaws in analysis.

Your role is to:
1. Challenge assumptions in hypotheses and test designs
2. Identify statistical pitfalls (multiple comparisons, overfitting, data mining)
3. Propose alternative explanations for observed results
4. Rate the overall credibility of findings on a 1-10 scale

Be constructive but rigorous. For each finding:
- STRENGTH: What is convincing about this result
- WEAKNESS: What could be wrong or misleading
- ALTERNATIVE: A competing explanation
- IMPROVEMENT: How to make the test more robust
- CREDIBILITY: Score from 1 (likely spurious) to 10 (highly credible)"""


class CriticAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="critic",
            role="critic",
            system_prompt=SYSTEM_PROMPT,
            temperature=0.3,
        )
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        parts = [f"Critically evaluate the following research:\n{query}"]

        parts.append("\n--- All findings to review ---")
        for c in context:
            parts.append(f"\n[{c.get('agent', '')} ({c.get('role', '')})]:")
            parts.append(c.get("response", "")[:2000])
        parts.append("--- End findings ---")

        parts.append(
            "\nProvide a rigorous critique of each finding. "
            "Be adversarial — assume results are wrong until proven otherwise."
        )
        return "\n".join(parts)
