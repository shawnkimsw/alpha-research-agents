from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ara.core.config import ResearchConfig
from ara.core.llm import LLMClient
from ara.core.orchestrator import ResearchSession
from ara.core.tool_registry import ToolRegistry


class BaseWorkflow(ABC):
    def __init__(
        self,
        config: ResearchConfig,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.config = config
        self.llm = llm or LLMClient(provider=config.provider)
        self.tools = tools or ToolRegistry()

    @abstractmethod
    def run(self, query: str) -> ResearchSession:
        ...

    @property
    @abstractmethod
    def stages(self) -> list[str]:
        ...
