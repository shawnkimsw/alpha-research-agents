from __future__ import annotations

import logging
from typing import Any

from ara.agents.critic import CriticAgent
from ara.agents.hypothesis import HypothesisAgent
from ara.agents.literature import LiteratureAgent
from ara.agents.quant import QuantAgent
from ara.agents.synthesizer import SynthesizerAgent
from ara.core.config import AgentConfig, ResearchConfig
from ara.core.llm import LLMClient
from ara.core.orchestrator import AgentState, ResearchSession
from ara.core.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)


class AlphaDiscoveryWorkflow:
    STAGES = [
        "hypothesis_generation",
        "literature_review",
        "quantitative_testing",
        "adversarial_critique",
        "synthesis",
    ]

    def __init__(
        self,
        config: ResearchConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.config = config or self._default_config()
        self.llm = llm or LLMClient(provider=self.config.provider)
        self.tools = tools or ToolRegistry()

    @staticmethod
    def _default_config() -> ResearchConfig:
        return ResearchConfig(
            name="alpha_discovery",
            description="Multi-agent alpha hypothesis discovery pipeline",
            agents=[
                AgentConfig(name="hypothesis", role="hypothesis_generator"),
                AgentConfig(name="literature", role="literature_reviewer"),
                AgentConfig(name="quant", role="quantitative_analyst",
                            tools=["market_data", "screener", "statistics"]),
                AgentConfig(name="critic", role="critic", temperature=0.3),
                AgentConfig(name="synthesizer", role="synthesizer", temperature=0.4),
            ],
        )

    @property
    def stages(self) -> list[str]:
        return self.STAGES

    def run(self, query: str) -> ResearchSession:
        session = ResearchSession(config=self.config)
        context: list[dict[str, Any]] = []

        agent_classes = [
            HypothesisAgent,
            LiteratureAgent,
            QuantAgent,
            CriticAgent,
            SynthesizerAgent,
        ]

        for stage, agent_cls in zip(self.STAGES, agent_classes):
            logger.info(f"stage: {stage}")

            agent_config = self._get_agent_config(stage)
            agent = agent_cls(config=agent_config, llm=self.llm, tools=self.tools)

            response = agent.run(query, context)

            finding = {
                "agent": agent.name,
                "role": agent_config.role if agent_config else stage,
                "stage": stage,
                "response": response,
            }
            context.append(finding)

            state = AgentState(name=agent.name)
            state.findings.append(finding)
            session.agent_states[agent.name] = state
            session.shared_context.append(finding)

            logger.info(f"stage '{stage}' completed ({len(response)} chars)")

        session.final_report = context[-1].get("response", "")
        return session

    def _get_agent_config(self, stage: str) -> AgentConfig | None:
        role_map = {
            "hypothesis_generation": "hypothesis_generator",
            "literature_review": "literature_reviewer",
            "quantitative_testing": "quantitative_analyst",
            "adversarial_critique": "critic",
            "synthesis": "synthesizer",
        }
        role = role_map.get(stage)
        for ac in self.config.agents:
            if ac.role == role:
                return ac
        return None
