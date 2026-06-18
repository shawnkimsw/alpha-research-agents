from __future__ import annotations

from typing import Any

import numpy as np

from ara.tools.base import BaseTool, ToolResult


class StatisticsTool(BaseTool):
    name = "statistics"
    description = (
        "Compute statistical tests on return series. "
        "Supports t-test, autocorrelation, and stationarity analysis."
    )

    def execute(
        self,
        returns: list[float],
        test: str = "t_test",
        **kwargs: Any,
    ) -> ToolResult:
        arr = np.array(returns)

        if len(arr) < 5:
            return ToolResult(success=False, data=None, error="need at least 5 observations")

        if test == "t_test":
            return self._t_test(arr)
        elif test == "autocorrelation":
            lags = kwargs.get("lags", 5)
            return self._autocorrelation(arr, lags)
        elif test == "normality":
            return self._normality_test(arr)
        elif test == "summary":
            return self._summary_stats(arr)
        else:
            return ToolResult(success=False, data=None, error=f"unknown test: {test}")

    def _t_test(self, arr: np.ndarray) -> ToolResult:
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        n = len(arr)
        se = std / np.sqrt(n)
        t_stat = mean / se if se > 0 else 0.0

        return ToolResult(
            success=True,
            data={
                "test": "t_test",
                "mean": round(mean, 6),
                "std": round(std, 6),
                "t_statistic": round(t_stat, 4),
                "n": n,
                "significant_5pct": abs(t_stat) > 1.96,
            },
        )

    def _autocorrelation(self, arr: np.ndarray, lags: int) -> ToolResult:
        n = len(arr)
        mean = np.mean(arr)
        var = np.var(arr)
        if var == 0:
            return ToolResult(success=True, data={"test": "autocorrelation", "acf": {}})

        acf = {}
        for lag in range(1, min(lags + 1, n)):
            c = np.mean((arr[lag:] - mean) * (arr[:-lag] - mean)) / var
            acf[f"lag_{lag}"] = round(float(c), 4)

        return ToolResult(success=True, data={"test": "autocorrelation", "acf": acf})

    def _normality_test(self, arr: np.ndarray) -> ToolResult:
        from scipy import stats
        stat, p_value = stats.jarque_bera(arr)
        return ToolResult(
            success=True,
            data={
                "test": "jarque_bera",
                "statistic": round(float(stat), 4),
                "p_value": round(float(p_value), 6),
                "is_normal_5pct": p_value > 0.05,
                "skewness": round(float(stats.skew(arr)), 4),
                "kurtosis": round(float(stats.kurtosis(arr)), 4),
            },
        )

    def _summary_stats(self, arr: np.ndarray) -> ToolResult:
        return ToolResult(
            success=True,
            data={
                "test": "summary",
                "mean": round(float(np.mean(arr)), 6),
                "median": round(float(np.median(arr)), 6),
                "std": round(float(np.std(arr, ddof=1)), 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
                "skewness": round(float(self._skew(arr)), 4),
                "kurtosis": round(float(self._kurtosis(arr)), 4),
                "n": len(arr),
            },
        )

    @staticmethod
    def _skew(arr: np.ndarray) -> float:
        n = len(arr)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        return float(n / ((n - 1) * (n - 2)) * np.sum(((arr - mean) / std) ** 3))

    @staticmethod
    def _kurtosis(arr: np.ndarray) -> float:
        n = len(arr)
        mean = np.mean(arr)
        std = np.std(arr, ddof=1)
        if std == 0:
            return 0.0
        k4 = np.mean(((arr - mean) / std) ** 4)
        return float(k4 - 3)

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "returns": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Array of return values",
                },
                "test": {
                    "type": "string",
                    "enum": ["t_test", "autocorrelation", "normality", "summary"],
                    "description": "Statistical test to run",
                },
                "lags": {
                    "type": "integer",
                    "description": "Number of lags for autocorrelation",
                },
            },
            "required": ["returns"],
        }
