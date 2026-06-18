"""End-to-end test of the research loop with a mock LLM.

Verifies the full pipeline: hypothesis → literature → codegen → validation →
HPO → backtest → convergence → critic → loop iteration.
"""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from ara.core.config import AgentConfig, ResearchConfig, WorkflowConfig
from ara.core.message import Message, Role
from ara.engine.criteria import ConvergenceCriteria
from ara.engine.hpo import HPOConfig
from ara.workflows.research_loop import ResearchLoop


MOCK_SIGNAL_CODE = '''
import numpy as np
import pandas as pd
from ara.engine.signal import BaseSignal, SignalOutput

class MomentumSignal(BaseSignal):
    def generate(self, factors, prices):
        lookback = self.params.get("lookback", 20)
        ret = prices.pct_change(lookback).shift(1)
        ranked = self.cross_sectional_rank(ret)
        w = ranked / ranked.abs().sum(axis=1).values[:, None].clip(min=1e-10)
        w = self.apply_position_limits(w.fillna(0), self.params.get("max_weight", 0.1))
        return SignalOutput(weights=w, metadata={"lookback": lookback})
'''


def _make_prices(n_days=250, n_assets=5, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    assets = [f"ASSET_{i}" for i in range(n_assets)]
    returns = pd.DataFrame(
        rng.randn(n_days, n_assets) * 0.02,
        index=dates,
        columns=assets,
    )
    return (1 + returns).cumprod() * 100


def _make_mock_llm():
    """Create a mock LLM that returns canned responses based on system prompt."""
    mock = MagicMock()
    call_count = {"n": 0}

    def mock_chat(messages, config, tools=None):
        call_count["n"] += 1
        role = config.role

        if role == "hypothesis_generator":
            content = (
                "HYPOTHESIS: Cross-sectional momentum signals in equities\n"
                "MECHANISM: Price continuation due to slow information diffusion\n"
                "SIGNAL: Long winners, short losers over 20-day lookback"
            )
        elif role == "literature_reviewer":
            content = (
                "Jegadeesh and Titman (1993) document momentum profits.\n"
                "McLean and Pontiff (2016) show 58% decay post-publication."
            )
        elif role == "code_generator":
            content = f"```python\n{MOCK_SIGNAL_CODE}\n```"
        elif role == "critic":
            content = (
                "CLAIM: Momentum signal\n"
                "WEAKNESS: May be exposed to momentum crash risk\n"
                "SEVERITY: Major\n"
                "OVERALL CREDIBILITY: 6/10\n"
                "KILL/PROCEED: PROCEED with caution"
            )
        else:
            content = "Acknowledged."

        return Message(role=Role.ASSISTANT, content=content)

    mock.chat = mock_chat
    return mock


def test_full_loop_runs_to_completion():
    """E2E: the loop runs multiple iterations without crashing."""
    config = ResearchConfig(
        name="e2e_test",
        agents=[
            AgentConfig(name="hypothesis", role="hypothesis_generator"),
            AgentConfig(name="literature", role="literature_reviewer"),
            AgentConfig(name="codegen", role="code_generator", temperature=0.2),
            AgentConfig(name="critic", role="critic", temperature=0.3),
        ],
        workflow=WorkflowConfig(name="research_loop"),
    )

    prices = _make_prices()
    mock_llm = _make_mock_llm()

    criteria = ConvergenceCriteria(
        min_sharpe=100.0,  # impossible — forces multiple iterations
        min_ic_tstat=100.0,
        min_ic_ir=100.0,
    )

    hpo_config = HPOConfig(
        search_space={"lookback": [10, 20], "max_weight": [0.05, 0.1]},
        n_trials=5,
        early_stop_patience=10,
        min_trials_before_stop=5,
    )

    loop = ResearchLoop(
        config=config,
        llm=mock_llm,
        max_iterations=3,
        convergence_criteria=criteria,
        hpo_config=hpo_config,
        test_data=prices,
    )

    result = loop.run_loop("test momentum signal")

    assert len(result.iterations) == 3
    assert not result.converged
    assert result.best_iteration >= 1

    for ir in result.iterations:
        assert ir.hypothesis != ""
        assert ir.literature != ""
        assert ir.generated_code != ""
        assert ir.validation is not None
        assert ir.validation.valid
        assert ir.hpo_result is not None
        assert ir.backtest_result is not None
        assert ir.convergence is not None
        assert ir.critic_feedback != ""


def test_loop_converges_with_low_thresholds():
    """E2E: the loop converges on first iteration with easy thresholds."""
    config = ResearchConfig(
        name="e2e_converge",
        agents=[
            AgentConfig(name="hypothesis", role="hypothesis_generator"),
            AgentConfig(name="literature", role="literature_reviewer"),
            AgentConfig(name="codegen", role="code_generator", temperature=0.2),
            AgentConfig(name="critic", role="critic", temperature=0.3),
        ],
        workflow=WorkflowConfig(name="research_loop"),
    )

    prices = _make_prices()
    mock_llm = _make_mock_llm()

    criteria = ConvergenceCriteria(
        min_sharpe=-10.0,  # trivially easy
        min_ic_tstat=-10.0,
        min_ic_ir=-10.0,
        max_drawdown=-0.99,
        min_hit_rate=0.0,
        max_turnover=999.0,
    )

    loop = ResearchLoop(
        config=config,
        llm=mock_llm,
        max_iterations=5,
        convergence_criteria=criteria,
        test_data=prices,
    )

    result = loop.run_loop("easy convergence test")

    assert len(result.iterations) == 1
    assert result.converged
    assert result.best_iteration == 1


def test_session_output_structure():
    """E2E: run() returns a properly structured ResearchSession."""
    config = ResearchConfig(
        name="e2e_session",
        agents=[
            AgentConfig(name="hypothesis", role="hypothesis_generator"),
            AgentConfig(name="literature", role="literature_reviewer"),
            AgentConfig(name="codegen", role="code_generator", temperature=0.2),
            AgentConfig(name="critic", role="critic", temperature=0.3),
        ],
        workflow=WorkflowConfig(name="research_loop"),
    )

    prices = _make_prices()
    mock_llm = _make_mock_llm()

    criteria = ConvergenceCriteria(
        min_sharpe=-10.0,
        min_ic_tstat=-10.0,
        min_ic_ir=-10.0,
        max_drawdown=-0.99,
        min_hit_rate=0.0,
        max_turnover=999.0,
    )

    loop = ResearchLoop(
        config=config,
        llm=mock_llm,
        max_iterations=1,
        convergence_criteria=criteria,
        test_data=prices,
    )

    session = loop.run("test session")

    assert session.final_report != ""
    assert "CONVERGED" in session.final_report
    assert len(session.shared_context) > 0
