from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ara.tools.base import BaseTool, ToolResult


class ScreenerTool(BaseTool):
    name = "screener"
    description = (
        "Screen assets based on quantitative criteria. "
        "Supports momentum, volatility, and mean-reversion filters."
    )

    def execute(
        self,
        tickers: list[str],
        metric: str = "momentum",
        lookback: int = 63,
        top_n: int = 5,
        **kwargs: Any,
    ) -> ToolResult:
        rng = np.random.RandomState(hash(tuple(tickers)) % 2**31)
        dates = pd.date_range("2024-01-01", periods=252, freq="B")

        results = []
        for ticker in tickers:
            returns = rng.randn(252) * 0.02
            prices = 100 * np.exp(np.cumsum(returns))

            if metric == "momentum":
                score = float(prices[-1] / prices[-lookback] - 1)
            elif metric == "volatility":
                score = float(np.std(returns[-lookback:]) * np.sqrt(252))
            elif metric == "mean_reversion":
                ma = np.mean(prices[-lookback:])
                score = float((prices[-1] - ma) / ma)
            else:
                return ToolResult(success=False, data=None, error=f"unknown metric: {metric}")

            results.append({
                "ticker": ticker,
                "metric": metric,
                "score": round(score, 4),
                "lookback": lookback,
            })

        results.sort(key=lambda x: abs(x["score"]), reverse=True)
        return ToolResult(
            success=True,
            data={"metric": metric, "top": results[:top_n], "total_screened": len(tickers)},
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "tickers": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of ticker symbols to screen",
                },
                "metric": {
                    "type": "string",
                    "enum": ["momentum", "volatility", "mean_reversion"],
                    "description": "Screening metric",
                },
                "lookback": {"type": "integer", "description": "Lookback period in bars"},
                "top_n": {"type": "integer", "description": "Number of top results to return"},
            },
            "required": ["tickers"],
        }
