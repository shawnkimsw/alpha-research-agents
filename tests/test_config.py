import pytest
from pydantic import ValidationError

from ara.core.config import (
    AgentConfig,
    ConvergenceConfig,
    EngineConfig,
    HPOSearchConfig,
    ResearchConfig,
    ToolConfig,
    WorkflowConfig,
)


class TestAgentConfig:
    def test_defaults(self):
        ac = AgentConfig(name="test", role="tester")
        assert ac.model == "gpt-4o"
        assert ac.temperature == 0.7

    def test_invalid_temperature(self):
        with pytest.raises(ValidationError):
            AgentConfig(name="test", role="tester", temperature=3.0)


class TestConvergenceConfig:
    def test_defaults(self):
        cc = ConvergenceConfig()
        assert cc.min_sharpe == 0.5
        assert cc.min_ic_tstat == 2.0
        assert cc.min_ic_ir == 0.3
        assert cc.max_drawdown == -0.3

    def test_custom(self):
        cc = ConvergenceConfig(min_sharpe=1.0, max_turnover=3.0)
        assert cc.min_sharpe == 1.0
        assert cc.max_turnover == 3.0


class TestHPOSearchConfig:
    def test_defaults(self):
        hc = HPOSearchConfig()
        assert hc.n_trials == 100
        assert hc.objective == "ic_ir"

    def test_with_search_space(self):
        hc = HPOSearchConfig(
            search_space={"lookback": [10, 20, 30]},
            n_trials=50,
        )
        assert hc.search_space["lookback"] == [10, 20, 30]
        assert hc.n_trials == 50


class TestEngineConfig:
    def test_defaults(self):
        ec = EngineConfig()
        assert ec.max_iterations == 10
        assert ec.framework_path == ""
        assert isinstance(ec.convergence, ConvergenceConfig)
        assert isinstance(ec.hpo, HPOSearchConfig)

    def test_nested(self):
        ec = EngineConfig(
            framework_path="/path/to/framework",
            convergence=ConvergenceConfig(min_sharpe=2.0),
            hpo=HPOSearchConfig(n_trials=200),
        )
        assert ec.convergence.min_sharpe == 2.0
        assert ec.hpo.n_trials == 200


class TestResearchConfig:
    def test_valid(self):
        rc = ResearchConfig(
            name="test",
            agents=[AgentConfig(name="a", role="r")],
        )
        assert rc.provider == "openai"
        assert isinstance(rc.engine, EngineConfig)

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

    def test_with_engine(self):
        rc = ResearchConfig(
            name="test",
            agents=[AgentConfig(name="a", role="r")],
            engine=EngineConfig(max_iterations=5),
        )
        assert rc.engine.max_iterations == 5


class TestWorkflowConfig:
    def test_defaults(self):
        wc = WorkflowConfig(name="test")
        assert wc.max_rounds == 10
