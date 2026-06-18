from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from ara.core.config import AgentConfig, EngineConfig, ResearchConfig, WorkflowConfig
from ara.engine.backtest import BacktestResult
from ara.engine.criteria import ConvergenceCriteria, ConvergenceResult
from ara.engine.hpo import HPOConfig, HPOResult
from ara.engine.validator import ValidationResult
from ara.workflows.research_loop import (
    IterationResult,
    LoopResult,
    ResearchLoop,
)


def _make_config():
    return ResearchConfig(
        name="test-loop",
        agents=[
            AgentConfig(name="hypothesis", role="hypothesis_generator"),
            AgentConfig(name="literature", role="literature_reviewer"),
            AgentConfig(name="codegen", role="code_generator"),
            AgentConfig(name="critic", role="critic"),
        ],
        workflow=WorkflowConfig(name="research_loop"),
    )


def _make_prices(n_days=60, n_assets=3, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    assets = [f"A{i}" for i in range(n_assets)]
    returns = pd.DataFrame(
        rng.randn(n_days, n_assets) * 0.02,
        index=dates,
        columns=assets,
    )
    prices = (1 + returns).cumprod() * 100
    return prices


class TestIterationResult:
    def test_not_converged_by_default(self):
        ir = IterationResult(iteration=1)
        assert not ir.converged

    def test_converged_when_criteria_met(self):
        ir = IterationResult(
            iteration=1,
            convergence=ConvergenceResult(converged=True, score=10.0),
        )
        assert ir.converged

    def test_summary(self):
        ir = IterationResult(
            iteration=3,
            backtest_result=BacktestResult(sharpe=1.2, ic_ir=0.4),
            convergence=ConvergenceResult(converged=False, score=6.0),
        )
        s = ir.summary()
        assert "Iteration 3" in s
        assert "1.2" in s


class TestLoopResult:
    def test_summary(self):
        lr = LoopResult(
            query="test",
            converged=True,
            best_iteration=2,
            best_metrics={"sharpe": 1.5, "ic_ir": 0.5},
        )
        s = lr.summary()
        assert "CONVERGED" in s
        assert "1.5" in s


class TestResearchLoopInit:
    def test_stages(self):
        config = _make_config()
        loop = ResearchLoop(config, max_iterations=3)
        assert "hypothesis" in loop.stages
        assert "codegen" in loop.stages
        assert "convergence" in loop.stages
        assert len(loop.stages) == 8


class TestResearchLoopIteration:
    @patch.object(ResearchLoop, "_run_backtest")
    @patch.object(ResearchLoop, "_run_hpo")
    def test_iteration_stops_on_validation_failure(self, mock_hpo, mock_bt):
        config = _make_config()
        loop = ResearchLoop(config, max_iterations=1)

        loop._hypothesis_agent = MagicMock()
        loop._hypothesis_agent.run.return_value = "H1: momentum decays"

        loop._literature_agent = MagicMock()
        loop._literature_agent.run.return_value = "Literature supports momentum."

        loop._codegen_agent = MagicMock()
        loop._codegen_agent.run.return_value = "this is not valid python code @@#$"

        loop._critic_agent = MagicMock()

        result = loop._run_iteration(1, "test query", [])
        assert result.validation is not None
        assert not result.validation.valid
        mock_hpo.assert_not_called()
        mock_bt.assert_not_called()

    @patch.object(ResearchLoop, "_run_backtest")
    @patch.object(ResearchLoop, "_run_hpo")
    def test_iteration_proceeds_through_hpo(self, mock_hpo, mock_bt):
        config = _make_config()
        prices = _make_prices()
        loop = ResearchLoop(config, max_iterations=1, test_data=prices)

        loop._hypothesis_agent = MagicMock()
        loop._hypothesis_agent.run.return_value = "H1: momentum"

        loop._literature_agent = MagicMock()
        loop._literature_agent.run.return_value = "Literature review."

        valid_code = '''
import numpy as np
import pandas as pd
from ara.engine.signal import BaseSignal, SignalOutput

class TestSig(BaseSignal):
    def generate(self, factors, prices):
        ret = prices.pct_change(20).shift(1)
        ranked = self.cross_sectional_rank(ret)
        w = ranked / ranked.abs().sum(axis=1).values[:, None].clip(min=1e-10)
        return SignalOutput(weights=w.fillna(0), metadata={})
'''
        loop._codegen_agent = MagicMock()
        loop._codegen_agent.run.return_value = f"```python\n{valid_code}\n```"

        mock_hpo.return_value = HPOResult(
            best_params={"lookback": 20},
            best_score=0.3,
            n_trials=10,
            n_completed=10,
        )
        mock_bt.return_value = BacktestResult(sharpe=0.8, ic_ir=0.4, ic_tstat=2.5)

        loop._critic_agent = MagicMock()
        loop._critic_agent.run.return_value = "Needs improvement."

        result = loop._run_iteration(1, "test query", [])
        assert result.validation.valid
        mock_hpo.assert_called_once()
        mock_bt.assert_called_once()
        assert result.convergence is not None


class TestResearchLoopBuildSession:
    def test_builds_session_from_loop_result(self):
        config = _make_config()
        loop = ResearchLoop(config, max_iterations=1)

        lr = LoopResult(
            query="test",
            iterations=[
                IterationResult(
                    iteration=1,
                    hypothesis="H1",
                    literature="L1",
                    generated_code="code",
                    critic_feedback="feedback",
                ),
            ],
            converged=False,
            best_iteration=1,
        )
        session = loop._build_session("test", lr)
        assert len(session.shared_context) == 4
        assert session.final_report != ""
