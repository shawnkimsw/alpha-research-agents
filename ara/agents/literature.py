from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry
from ara.prompts.literature import SYSTEM, format_prompt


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
            system_prompt=SYSTEM,
        )
        if not config.system_prompt:
            config = config.model_copy(update={"system_prompt": SYSTEM})
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        hypotheses = "\n".join(
            c.get("response", "")[:1000]
            for c in context
            if c.get("role") == "hypothesis_generator"
        )
        return format_prompt(query, hypotheses or "No hypotheses generated yet.")
