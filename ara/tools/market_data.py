from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ara.tools.base import BaseTool, ToolResult


class MarketDataTool(BaseTool):
    name = "market_data"
    description = (
        "Fetch historical OHLCV price data for given tickers. "
        "Returns summary statistics and recent price action."
    )

    def execute(
        self,
        tickers: list[str],
        start: str = "2020-01-01",
        end: str = "2024-12-31",
        interval: str = "1d",
        **kwargs: Any,
    ) -> ToolResult:
        try:
            import yfinance as yf
        except ImportError:
            return self._generate_synthetic(tickers, start, end)

        try:
            data = yf.download(
                tickers, start=start, end=end, interval=interval, progress=False
            )
            if data.empty:
                return ToolResult(success=False, data=None, error="no data returned")

            summary = self._summarize(data, tickers)
            return ToolResult(success=True, data=summary)
        except Exception as e:
            return ToolResult(success=False, data=None, error=str(e))

    def _generate_synthetic(
        self, tickers: list[str], start: str, end: str
    ) -> ToolResult:
        dates = pd.date_range(start, end, freq="B")
        rng = np.random.RandomState(42)
        summary = {}
        for ticker in tickers:
            returns = rng.randn(len(dates)) * 0.015
            prices = 100 * np.exp(np.cumsum(returns))
            s = pd.Series(prices, index=dates)
            summary[ticker] = {
                "start_price": round(float(s.iloc[0]), 2),
                "end_price": round(float(s.iloc[-1]), 2),
                "total_return": round(float(s.iloc[-1] / s.iloc[0] - 1), 4),
                "annualized_vol": round(float(np.std(returns) * np.sqrt(252)), 4),
                "max_drawdown": round(float(((s / s.cummax()) - 1).min()), 4),
                "n_observations": len(dates),
            }
        return ToolResult(success=True, data={"source": "synthetic", "tickers": summary})

    def _summarize(self, data: pd.DataFrame, tickers: list[str]) -> dict[str, Any]:
        summary = {}
        close = data["Close"] if "Close" in data.columns else data
        for ticker in tickers:
            if ticker not in close.columns:
                continue
            s = close[ticker].dropna()
            if s.empty:
                continue
            returns = s.pct_change().dropna()
            summary[ticker] = {
                "start_price": round(float(s.iloc[0]), 2),
                "end_price": round(float(s.iloc[-1]), 2),
                "total_return": round(float(s.iloc[-1] / s.iloc[0] - 1), 4),
                "annualized_vol": round(float(returns.std() * np.sqrt(252)), 4),
                "max_drawdown": round(float(((s / s.cummax()) - 1).min()), 4),
                "n_observations": len(s),
            }
        return {"source": "yfinance", "tickers": summary}

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of ticker symbols",
                },
                "start": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
                "end": {"type": "string", "description": "End date (YYYY-MM-DD)"},
                "interval": {
                    "type": "string",
                    "enum": ["1d", "1h", "5m"],
                    "description": "Data interval",
                },
            },
            "required": ["tickers"],
        }
