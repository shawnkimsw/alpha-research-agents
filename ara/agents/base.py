from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.message import Message, Role
from ara.core.tool_registry import ToolRegistry


class BaseAgent(ABC):
    def __init__(
        self,
        config: AgentConfig,
        llm: LLMClient,
        tools: ToolRegistry,
    ) -> None:
        self.config = config
        self.llm = llm
        self.tools = tools
        self.messages: list[Message] = []

        if config.system_prompt:
            self.messages.append(Message(role=Role.SYSTEM, content=config.system_prompt))

    @property
    def name(self) -> str:
        return self.config.name

    @abstractmethod
    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        ...

    def run(self, query: str, context: list[dict[str, Any]] | None = None) -> str:
        system_msgs = [m for m in self.messages if m.role == Role.SYSTEM]
        self.messages = system_msgs

        prompt = self.build_prompt(query, context or [])
        self.messages.append(Message(role=Role.USER, content=prompt))

        tool_schemas = self.tools.get_schemas(self.config.tools or None)
        response = self.llm.chat(self.messages, self.config, tool_schemas or None)
        self.messages.append(response)

        return response.content
