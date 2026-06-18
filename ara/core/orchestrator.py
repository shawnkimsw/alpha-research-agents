from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ara.core.config import ResearchConfig
from ara.core.llm import LLMClient
from ara.core.message import Message, Role
from ara.core.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentState:
    name: str
    messages: list[Message] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    round_count: int = 0


@dataclass
class ResearchSession:
    config: ResearchConfig
    agent_states: dict[str, AgentState] = field(default_factory=dict)
    shared_context: list[dict[str, Any]] = field(default_factory=list)
    final_report: str = ""


class Orchestrator:
    def __init__(
        self,
        config: ResearchConfig,
        tool_registry: ToolRegistry,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.config = config
        self.tools = tool_registry
        self.llm = llm_client or LLMClient(provider=config.provider)
        self._session: ResearchSession | None = None

    def _init_session(self) -> ResearchSession:
        session = ResearchSession(config=self.config)
        for agent_config in self.config.agents:
            state = AgentState(name=agent_config.name)
            if agent_config.system_prompt:
                state.messages.append(
                    Message(role=Role.SYSTEM, content=agent_config.system_prompt)
                )
            session.agent_states[agent_config.name] = state
        return session

    def run(self, query: str) -> ResearchSession:
        session = self._init_session()
        self._session = session

        for agent_config in self.config.agents:
            state = session.agent_states[agent_config.name]
            context = self._build_context(query, session, agent_config.name)
            state.messages.append(Message(role=Role.USER, content=context))

            response = self._run_agent_loop(agent_config.name, state)
            finding = {
                "agent": agent_config.name,
                "role": agent_config.role,
                "response": response,
            }
            state.findings.append(finding)
            session.shared_context.append(finding)

            logger.info(f"agent '{agent_config.name}' completed")

        return session

    def _run_agent_loop(self, agent_name: str, state: AgentState) -> str:
        agent_config = next(
            a for a in self.config.agents if a.name == agent_name
        )
        max_tool_rounds = 10

        for _ in range(max_tool_rounds):
            tool_schemas = self.tools.get_schemas(agent_config.tools or None)
            response = self.llm.chat(state.messages, agent_config, tool_schemas or None)
            state.messages.append(response)
            state.round_count += 1

            if not response.tool_calls:
                return response.content

            for tc in response.tool_calls:
                fn = tc["function"]
                result = self.tools.execute(fn["name"], fn["arguments"])
                tool_msg = Message(
                    role=Role.TOOL,
                    content=json.dumps(result.to_dict()),
                    tool_call_id=tc["id"],
                )
                state.messages.append(tool_msg)

        return state.messages[-1].content if state.messages else ""

    def _build_context(
        self, query: str, session: ResearchSession, agent_name: str
    ) -> str:
        parts = [f"Research query: {query}"]

        if session.shared_context:
            parts.append("\n--- Previous findings ---")
            for finding in session.shared_context:
                parts.append(
                    f"\n[{finding['agent']} ({finding['role']})]:\n{finding['response']}"
                )
            parts.append("\n--- End previous findings ---")

        return "\n".join(parts)
