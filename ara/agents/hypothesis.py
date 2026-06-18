from __future__ import annotations

from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry
from ara.prompts.hypothesis import SYSTEM, format_prompt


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
            system_prompt=SYSTEM,
        )
        if not config.system_prompt:
            config = config.model_copy(update={"system_prompt": SYSTEM})
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        return format_prompt(query, context)
