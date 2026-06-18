import pytest
from pydantic import ValidationError

from ara.core.config import AgentConfig, ResearchConfig, ToolConfig, WorkflowConfig


class TestAgentConfig:
    def test_defaults(self):
        ac = AgentConfig(name="test", role="tester")
        assert ac.model == "gpt-4o"
        assert ac.temperature == 0.7

    def test_invalid_temperature(self):
        with pytest.raises(ValidationError):
            AgentConfig(name="test", role="tester", temperature=3.0)


class TestResearchConfig:
    def test_valid(self):
        rc = ResearchConfig(
            name="test",
            agents=[AgentConfig(name="a", role="r")],
        )
        assert rc.provider == "openai"

    def test_no_agents(self):
        with pytest.raises(ValidationError, match="at least one agent"):
            ResearchConfig(name="test", agents=[])

    def test_with_tools(self):
        rc = ResearchConfig(
            name="test",
            agents=[AgentConfig(name="a", role="r")],
            tools=[ToolConfig(name="t", module="m", class_name="C")],
        )
        assert len(rc.tools) == 1


class TestWorkflowConfig:
    def test_defaults(self):
        wc = WorkflowConfig(name="test")
        assert wc.max_rounds == 10
