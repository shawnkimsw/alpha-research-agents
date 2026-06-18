from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    sharpe: float = 0.0
    sortino: float = 0.0
    calmar: float = 0.0
    max_drawdown: float = 0.0
    annual_return: float = 0.0
    annual_vol: float = 0.0
    total_return: float = 0.0
    ic_mean: float = 0.0
    ic_ir: float = 0.0
    ic_tstat: float = 0.0
    ic_hit_rate: float = 0.0
    turnover: float = 0.0
    period_sharpes: dict[str, float] = field(default_factory=dict)
    period_ic_irs: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def has_metrics(self) -> bool:
        return self.sharpe != 0.0 or self.ic_ir != 0.0 or self.annual_return != 0.0

    def summary(self) -> str:
        lines = [
            "Backtest Results",
            "=" * 50,
            f"  Sharpe .............. {self.sharpe:.4f}",
            f"  Sortino ............. {self.sortino:.4f}",
            f"  Calmar .............. {self.calmar:.4f}",
            f"  Max Drawdown ........ {self.max_drawdown:.4f}",
            f"  Annual Return ....... {self.annual_return:.4f}",
            f"  Annual Vol .......... {self.annual_vol:.4f}",
            f"  IC Mean ............. {self.ic_mean:.4f}",
            f"  IC IR ............... {self.ic_ir:.4f}",
            f"  IC t-stat ........... {self.ic_tstat:.4f}",
            f"  IC Hit Rate ......... {self.ic_hit_rate:.4f}",
            f"  Turnover ............ {self.turnover:.4f}",
        ]
        if self.period_sharpes:
            lines.append("\n  Per-Period Sharpe:")
            for k, v in sorted(self.period_sharpes.items()):
                lines.append(f"    {k}: {v:.4f}")
        if self.period_ic_irs:
            lines.append("\n  Per-Period IC-IR:")
            for k, v in sorted(self.period_ic_irs.items()):
                lines.append(f"    {k}: {v:.4f}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpe": self.sharpe,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "max_drawdown": self.max_drawdown,
            "annual_return": self.annual_return,
            "annual_vol": self.annual_vol,
            "total_return": self.total_return,
            "ic_mean": self.ic_mean,
            "ic_ir": self.ic_ir,
            "ic_tstat": self.ic_tstat,
            "ic_hit_rate": self.ic_hit_rate,
            "turnover": self.turnover,
            "period_sharpes": self.period_sharpes,
            "period_ic_irs": self.period_ic_irs,
        }


class BacktestRunner:
    """Interface to an external backtest engine.

    This class delegates actual backtesting to an external research framework
    (e.g., the research-framework pipeline). It handles:
    - Loading strategy configs
    - Running backtests via the framework's Strategy class
    - Extracting standardized metrics into BacktestResult

    The runner can operate in two modes:
    1. Framework mode: imports and calls the external Strategy/backtest classes
    2. Subprocess mode: runs the backtest as a subprocess with a config YAML
    """

    def __init__(
        self,
        framework_path: str | Path | None = None,
        data_paths: dict[str, str] | None = None,
    ) -> None:
        self.framework_path = Path(framework_path) if framework_path else None
        self.data_paths = data_paths or {}
        self._framework_loaded = False

    def run_from_config(self, config: dict[str, Any]) -> BacktestResult:
        """Run a backtest from a strategy config dict.

        Attempts framework import first, falls back to subprocess execution.
        """
        if self.framework_path:
            return self._run_framework(config)
        return self._run_standalone(config)

    def run_from_yaml(self, yaml_path: str | Path) -> BacktestResult:
        """Run a backtest from a YAML config file."""
        import yaml

        with open(yaml_path) as f:
            config = yaml.safe_load(f)
        return self.run_from_config(config)

    def _run_framework(self, config: dict[str, Any]) -> BacktestResult:
        """Run via the external research framework's Strategy class."""
        import sys

        fw_path = str(self.framework_path)
        if fw_path not in sys.path:
            sys.path.insert(0, fw_path)

        try:
            strategy_mod = importlib.import_module("common.strategy")
            backtest_mod = importlib.import_module("common.backtest")

            start = config["global_config"]["start"]
            end = config["global_config"]["end"]

            strat = strategy_mod.Strategy(config, "backtest", start, end)

            raw_data = self._load_data(config)
            strat.set_data(raw_data)

            weights_df = strat.get_weights()
            bt_result = backtest_mod.run_backtest(
                price_df=strat.data,
                weights_df=weights_df,
                commission=config["global_config"].get("commission", 0.001),
                slippage=config["global_config"].get("slippage", 0.0005),
            )

            return self._parse_framework_result(bt_result)

        except Exception as e:
            logger.error(f"framework backtest failed: {e}")
            return BacktestResult(raw={"error": str(e)})

    def _run_standalone(self, config: dict[str, Any]) -> BacktestResult:
        """Standalone backtest for configs that include inline signal logic.

        Uses vectorized return computation when no external framework is
        available. Expects weights to be pre-computed and passed in
        config["_precomputed_weights"].
        """
        weights = config.get("_precomputed_weights")
        prices = config.get("_precomputed_prices")
        if weights is None or prices is None:
            logger.warning("no precomputed data and no framework path — empty result")
            return BacktestResult()

        return self._backtest_from_arrays(prices, weights, config)

    def _backtest_from_arrays(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
        config: dict[str, Any],
    ) -> BacktestResult:
        common = prices.columns.intersection(weights.columns)
        prices = prices[common]
        weights = weights[common]

        idx = prices.index.intersection(weights.index)
        prices = prices.loc[idx]
        weights = weights.loc[idx]

        returns = prices.pct_change().iloc[1:]
        lagged_w = weights.shift(1).iloc[1:]
        returns = returns.loc[lagged_w.index]

        commission = config.get("global_config", {}).get("commission", 0.001)
        slippage = config.get("global_config", {}).get("slippage", 0.0005)
        turnover = lagged_w.diff().abs().sum(axis=1)
        cost = turnover * (commission + slippage)

        port_ret = (lagged_w * returns).sum(axis=1) - cost
        equity = (1 + port_ret).cumprod()

        if len(port_ret) < 2:
            return BacktestResult()

        ann = 252.0
        mean_r = float(port_ret.mean())
        std_r = float(port_ret.std())
        sharpe = mean_r / std_r * np.sqrt(ann) if std_r > 1e-10 else 0.0

        dd = (equity - equity.cummax()) / equity.cummax().clip(lower=1e-10)
        max_dd = float(dd.min())

        down = port_ret[port_ret < 0]
        down_std = float(down.std()) if len(down) > 1 else 1e-10
        sortino = mean_r / down_std * np.sqrt(ann) if down_std > 1e-10 else 0.0
        calmar = (mean_r * ann) / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

        return BacktestResult(
            sharpe=round(sharpe, 4),
            sortino=round(sortino, 4),
            calmar=round(calmar, 4),
            max_drawdown=round(max_dd, 4),
            annual_return=round(mean_r * ann, 4),
            annual_vol=round(std_r * np.sqrt(ann), 4),
            total_return=round(float(equity.iloc[-1] - 1), 4),
            turnover=round(float(turnover.mean()), 4),
        )

    def _load_data(self, config: dict[str, Any]) -> dict[str, Any]:
        gc = config.get("global_config", {})
        raw: dict[str, Any] = {}

        ohlcv_path = self.data_paths.get("ohlcv") or gc.get("ohlcv_path")
        if ohlcv_path and Path(ohlcv_path).exists():
            raw["ohlcv"] = pd.read_parquet(ohlcv_path)

        mcap_path = self.data_paths.get("marketcap") or gc.get("marketcap_path")
        if mcap_path and Path(mcap_path).exists():
            raw["marketcap"] = pd.read_csv(mcap_path)

        master_path = self.data_paths.get("master") or gc.get("master_path")
        if master_path and Path(master_path).exists():
            raw["master"] = pd.read_csv(master_path)

        return raw

    @staticmethod
    def _parse_framework_result(result: dict[str, Any]) -> BacktestResult:
        metrics = result.get("metrics", {})
        return BacktestResult(
            sharpe=metrics.get("sharpe_ratio", 0.0),
            sortino=metrics.get("sortino_ratio", 0.0),
            calmar=metrics.get("calmar_ratio", 0.0),
            max_drawdown=metrics.get("max_drawdown", 0.0),
            annual_return=metrics.get("annual_return", 0.0),
            annual_vol=metrics.get("annual_volatility", 0.0),
            total_return=metrics.get("total_return", 0.0),
            raw=result,
        )
