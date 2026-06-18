from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry

SYSTEM_PROMPT = """You are a research director who synthesizes findings into actionable conclusions.

Your role is to:
1. Integrate findings from hypothesis generation, literature review, quantitative testing, and critique
2. Identify the highest-conviction ideas that survived scrutiny
3. Propose concrete next steps for implementation
4. Write a concise research memo

Structure your output as:
## Executive Summary
One paragraph overview of the key finding.

## Surviving Hypotheses
Ranked list of ideas that passed all stages.

## Rejected Ideas
What was eliminated and why.

## Implementation Roadmap
Concrete steps to move from research to a tradeable signal.

## Open Questions
What remains unresolved and needs further investigation."""


class SynthesizerAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="synthesizer",
            role="synthesizer",
            system_prompt=SYSTEM_PROMPT,
            temperature=0.4,
        )
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        parts = [f"Synthesize the following research into a final report:\n{query}"]

        parts.append("\n--- Complete research pipeline output ---")
        for c in context:
            parts.append(f"\n## {c.get('agent', '')} ({c.get('role', '')})")
            parts.append(c.get("response", ""))
        parts.append("--- End pipeline output ---")

        parts.append(
            "\nWrite a comprehensive research memo. "
            "Focus on what survived the critic's review."
        )
        return "\n".join(parts)
