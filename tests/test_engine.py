import numpy as np
import pandas as pd
import pytest

from ara.engine.backtest import BacktestResult, BacktestRunner
from ara.engine.criteria import ConvergenceCriteria, ConvergenceResult
from ara.engine.hpo import HPOConfig, HPOEngine, HPOResult
from ara.engine.signal import BaseFactor, BaseSignal, SignalOutput
from ara.engine.validator import CodeValidator, ValidationResult


def _make_prices(n_days=250, n_assets=5, seed=42):
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    assets = [f"ASSET_{i}" for i in range(n_assets)]
    returns = pd.DataFrame(
        rng.randn(n_days, n_assets) * 0.02,
        index=dates,
        columns=assets,
    )
    prices = (1 + returns).cumprod() * 100
    return prices


# ── Signal contracts ──────────────────────────────────────────────


class TestSignalContracts:
    def test_signal_output_turnover(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        weights = pd.DataFrame(
            [[0.2, 0.8], [0.3, 0.7], [0.5, 0.5], [0.4, 0.6], [0.2, 0.8]],
            index=dates,
            columns=["A", "B"],
        )
        so = SignalOutput(weights=weights, metadata={})
        to = so.turnover()
        assert len(to) == 4
        assert so.mean_turnover() > 0

    def test_cross_sectional_rank(self):
        df = pd.DataFrame({"A": [10, 20], "B": [30, 5], "C": [20, 10]})
        ranked = BaseSignal.cross_sectional_rank(df)
        assert ranked.min().min() >= -1
        assert ranked.max().max() <= 1

    def test_vol_scale_no_nan_during_warmup(self):
        prices = _make_prices(n_days=30, n_assets=3)
        returns = prices.pct_change().iloc[1:]
        weights = pd.DataFrame(
            np.ones_like(returns.values) / 3,
            index=returns.index,
            columns=returns.columns,
        )
        scaled = BaseSignal.vol_scale(weights, returns, target_vol=0.15, lookback=60)
        nan_count = scaled.isna().sum().sum()
        assert nan_count == 0, f"vol_scale produced {nan_count} NaN values"

    def test_apply_position_limits(self):
        weights = pd.DataFrame({"A": [0.5, -0.8], "B": [-0.3, 0.6]})
        capped = BaseSignal.apply_position_limits(weights, max_weight=0.4)
        assert capped.abs().max().max() <= 0.4 + 1e-10


# ── Validator ────────────────────────────────────────────────────


VALID_SIGNAL_CODE = """
import numpy as np
import pandas as pd
from ara.engine.signal import BaseSignal, SignalOutput

class MomentumSignal(BaseSignal):
    def generate(self, factors, prices):
        lookback = self.params.get("lookback", 20)
        returns = prices.pct_change(lookback).shift(1)
        ranked = self.cross_sectional_rank(returns)
        weights = ranked / ranked.abs().sum(axis=1).values[:, None].clip(min=1e-10)
        return SignalOutput(weights=weights.fillna(0), metadata={"lookback": lookback})
"""

INVALID_SYNTAX = "class Foo(\n"

MISSING_METHOD = """
class BadSignal:
    def __init__(self):
        pass
"""


class TestCodeValidator:
    def test_valid_signal_passes_syntax_and_structure(self):
        v = CodeValidator()
        result = v.validate(VALID_SIGNAL_CODE, module_type="signal")
        assert result.valid
        assert result.module_name == "MomentumSignal"

    def test_syntax_error(self):
        v = CodeValidator()
        result = v.validate(INVALID_SYNTAX)
        assert not result.valid
        assert any("syntax" in e for e in result.errors)

    def test_missing_method(self):
        v = CodeValidator()
        result = v.validate(MISSING_METHOD, module_type="signal")
        assert not result.valid
        assert any("missing" in e for e in result.errors)

    def test_safety_warnings(self):
        code = """
import os
class Sig:
    def generate(self, factors, prices):
        os.system("rm -rf /")
"""
        v = CodeValidator()
        result = v.validate(code, module_type="signal")
        assert any("os.system" in w for w in result.warnings)

    def test_runtime_validation_with_data(self):
        v = CodeValidator()
        prices = _make_prices(n_days=60, n_assets=3)
        result = v.validate(VALID_SIGNAL_CODE, module_type="signal", test_data=prices)
        assert result.valid


# ── Convergence Criteria ────────────────────────────────────────


class TestConvergenceCriteria:
    def test_all_pass(self):
        criteria = ConvergenceCriteria()
        metrics = {
            "sharpe": 1.5,
            "ic_tstat": 3.0,
            "ic_ir": 0.5,
            "max_drawdown": -0.1,
            "ic_hit_rate": 0.6,
            "turnover": 2.0,
            "period_sharpes": {"2020": 0.5, "2021": 0.3},
        }
        result = criteria.evaluate(metrics)
        assert result.converged
        assert result.score == 10.0

    def test_sharpe_fail(self):
        criteria = ConvergenceCriteria()
        metrics = {
            "sharpe": 0.1,
            "ic_tstat": 3.0,
            "ic_ir": 0.5,
            "max_drawdown": -0.1,
            "ic_hit_rate": 0.6,
            "turnover": 2.0,
        }
        result = criteria.evaluate(metrics)
        assert not result.converged
        assert len(result.reasons) >= 1
        assert any("Sharpe" in r for r in result.reasons)

    def test_multiple_failures(self):
        criteria = ConvergenceCriteria()
        metrics = {
            "sharpe": 0.1,
            "ic_tstat": 0.5,
            "ic_ir": 0.05,
            "max_drawdown": -0.5,
            "ic_hit_rate": 0.45,
            "turnover": 10.0,
        }
        result = criteria.evaluate(metrics)
        assert not result.converged
        assert result.score < 5.0

    def test_none_metric_values(self):
        criteria = ConvergenceCriteria()
        metrics = {
            "sharpe": None,
            "ic_tstat": 3.0,
            "ic_ir": None,
            "max_drawdown": -0.1,
            "ic_hit_rate": 0.6,
            "turnover": 2.0,
        }
        result = criteria.evaluate(metrics)
        assert not result.converged
        assert any("Sharpe" in r for r in result.reasons)

    def test_none_period_sharpes(self):
        criteria = ConvergenceCriteria(require_all_periods=True, min_period_sharpe=0.1)
        metrics = {
            "sharpe": 1.0, "ic_tstat": 3.0, "ic_ir": 0.5,
            "max_drawdown": -0.1, "ic_hit_rate": 0.6, "turnover": 2.0,
            "period_sharpes": {"2020": 0.5, "2021": None},
        }
        result = criteria.evaluate(metrics)
        assert not result.converged

    def test_custom_thresholds(self):
        criteria = ConvergenceCriteria(min_sharpe=2.0, min_ic_ir=0.8)
        metrics = {
            "sharpe": 1.5,
            "ic_tstat": 3.0,
            "ic_ir": 0.5,
            "max_drawdown": -0.1,
            "ic_hit_rate": 0.6,
            "turnover": 2.0,
        }
        result = criteria.evaluate(metrics)
        assert not result.converged

    def test_feedback_generation(self):
        criteria = ConvergenceCriteria()
        result = ConvergenceResult(
            converged=False,
            score=4.0,
            checks={"sharpe >= 0.50": False, "ic_ir >= 0.30": True},
            reasons=["Sharpe 0.2 below threshold 0.5"],
        )
        feedback = criteria.feedback_for_agents(result)
        assert "CONVERGENCE NOT MET" in feedback
        assert "Sharpe" in feedback

    def test_converged_feedback(self):
        criteria = ConvergenceCriteria()
        result = ConvergenceResult(converged=True, score=10.0)
        feedback = criteria.feedback_for_agents(result)
        assert "ACHIEVED" in feedback

    def test_period_sharpe_failure(self):
        criteria = ConvergenceCriteria(require_all_periods=True, min_period_sharpe=0.0)
        metrics = {
            "sharpe": 1.0,
            "ic_tstat": 3.0,
            "ic_ir": 0.5,
            "max_drawdown": -0.1,
            "ic_hit_rate": 0.6,
            "turnover": 2.0,
            "period_sharpes": {"2020": 0.5, "2021": -0.3},
        }
        result = criteria.evaluate(metrics)
        assert not result.converged


# ── Backtest Runner ─────────────────────────────────────────────


class TestBacktestRunner:
    def test_standalone_backtest(self):
        prices = _make_prices(n_days=250, n_assets=5)
        weights = pd.DataFrame(
            np.ones_like(prices.values) / 5,
            index=prices.index,
            columns=prices.columns,
        )
        runner = BacktestRunner()
        config = {
            "_precomputed_weights": weights,
            "_precomputed_prices": prices,
            "global_config": {"commission": 0.001, "slippage": 0.0005},
        }
        result = runner.run_from_config(config)
        assert isinstance(result, BacktestResult)
        assert result.sharpe != 0.0
        assert result.max_drawdown <= 0

    def test_empty_without_data(self):
        runner = BacktestRunner()
        result = runner.run_from_config({})
        assert result.sharpe == 0.0

    def test_result_summary(self):
        result = BacktestResult(sharpe=1.5, ic_ir=0.4, max_drawdown=-0.15)
        summary = result.summary()
        assert "1.5000" in summary
        assert "Sharpe" in summary

    def test_result_to_dict(self):
        result = BacktestResult(sharpe=1.0, ic_ir=0.3)
        d = result.to_dict()
        assert d["sharpe"] == 1.0
        assert d["ic_ir"] == 0.3


# ── HPO Engine ──────────────────────────────────────────────────


class TestHPOEngine:
    def test_basic_optimization(self):
        config = HPOConfig(
            search_space={"x": [-2, -1, 0, 1, 2]},
            n_trials=20,
            early_stop_patience=50,
            min_trials_before_stop=20,
        )
        engine = HPOEngine(config)

        def objective(params):
            return -(params["x"] ** 2)

        result = engine.run(objective)
        assert isinstance(result, HPOResult)
        assert result.best_params["x"] == 0
        assert result.best_score == 0.0

    def test_multi_param(self):
        config = HPOConfig(
            search_space={
                "a": [1, 2, 3],
                "b": [10, 20, 30],
            },
            n_trials=30,
            early_stop_patience=50,
            min_trials_before_stop=30,
        )
        engine = HPOEngine(config)

        def objective(params):
            return -(params["a"] - 2) ** 2 - (params["b"] - 20) ** 2

        result = engine.run(objective)
        assert result.best_params["a"] == 2
        assert result.best_params["b"] == 20

    def test_handles_failures(self):
        config = HPOConfig(
            search_space={"x": [1, 2, 3]},
            n_trials=10,
            early_stop_patience=50,
            min_trials_before_stop=10,
        )
        engine = HPOEngine(config)

        call_count = 0

        def objective(params):
            nonlocal call_count
            call_count += 1
            if call_count % 2 == 0:
                return -9999
            return -params["x"]

        result = engine.run(objective)
        assert result.n_completed > 0

    def test_all_trials_fail(self):
        config = HPOConfig(
            search_space={"x": [1, 2, 3]},
            n_trials=10,
            early_stop_patience=50,
            min_trials_before_stop=10,
        )
        engine = HPOEngine(config)

        def objective(params):
            return -9999

        result = engine.run(objective)
        assert result.best_params == {}
        assert result.best_score == 0.0

    def test_summary(self):
        result = HPOResult(
            best_params={"x": 1},
            best_score=0.5,
            n_trials=50,
            n_completed=45,
        )
        s = result.summary()
        assert "0.5000" in s
        assert "45/50" in s
