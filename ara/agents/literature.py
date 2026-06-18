from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry

SYSTEM_PROMPT = """You are an academic finance researcher with deep knowledge of published literature.

Your role is to:
1. Identify relevant academic papers and their key findings
2. Assess whether a proposed alpha factor has been documented before
3. Evaluate the out-of-sample evidence for known anomalies
4. Identify methodological concerns in existing research

When reviewing hypotheses:
- Reference specific papers (authors, year, journal)
- Note whether the anomaly has survived post-publication
- Identify the closest existing factor that captures similar effects
- Highlight any known data-snooping or p-hacking concerns"""


class LiteratureAgent(BaseAgent):
    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="literature",
            role="literature_reviewer",
            system_prompt=SYSTEM_PROMPT,
        )
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        parts = [f"Review the academic literature relevant to:\n{query}"]

        hypotheses = [c for c in context if c.get("role") == "hypothesis_generator"]
        if hypotheses:
            parts.append("\nHypotheses to evaluate against existing literature:")
            for h in hypotheses:
                parts.append(h.get("response", "")[:1000])

        parts.append(
            "\nFor each hypothesis, assess: "
            "(1) novelty vs. known anomalies, "
            "(2) out-of-sample evidence, "
            "(3) methodological risks."
        )
        return "\n".join(parts)
