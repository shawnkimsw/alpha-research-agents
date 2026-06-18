import numpy as np
import pytest

from ara.tools.base import ToolResult
from ara.tools.market_data import MarketDataTool
from ara.tools.screener import ScreenerTool
from ara.tools.statistics import StatisticsTool


class TestToolResult:
    def test_success(self):
        r = ToolResult(success=True, data={"key": "value"})
        d = r.to_dict()
        assert d["success"] is True
        assert d["data"]["key"] == "value"

    def test_error(self):
        r = ToolResult(success=False, data=None, error="failed")
        d = r.to_dict()
        assert d["success"] is False
        assert d["error"] == "failed"


class TestMarketDataTool:
    def test_synthetic_fallback(self):
        tool = MarketDataTool()
        result = tool.execute(tickers=["AAPL", "MSFT"])
        assert result.success
        assert "AAPL" in result.data["tickers"]
        assert "total_return" in result.data["tickers"]["AAPL"]

    def test_schema(self):
        tool = MarketDataTool()
        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "market_data"
        assert "tickers" in schema["function"]["parameters"]["properties"]


class TestScreenerTool:
    def test_momentum_screen(self):
        tool = ScreenerTool()
        result = tool.execute(
            tickers=["AAPL", "MSFT", "GOOG", "AMZN", "META"],
            metric="momentum",
            top_n=3,
        )
        assert result.success
        assert len(result.data["top"]) == 3
        assert result.data["total_screened"] == 5

    def test_volatility_screen(self):
        tool = ScreenerTool()
        result = tool.execute(tickers=["BTC", "ETH"], metric="volatility")
        assert result.success

    def test_unknown_metric(self):
        tool = ScreenerTool()
        result = tool.execute(tickers=["AAPL"], metric="unknown")
        assert not result.success


class TestStatisticsTool:
    def test_t_test(self):
        rng = np.random.RandomState(42)
        returns = rng.randn(100).tolist()
        tool = StatisticsTool()
        result = tool.execute(returns=returns, test="t_test")
        assert result.success
        assert "t_statistic" in result.data

    def test_autocorrelation(self):
        returns = [0.01, -0.01, 0.02, -0.02, 0.01, -0.01, 0.03, -0.03, 0.01, -0.01]
        tool = StatisticsTool()
        result = tool.execute(returns=returns, test="autocorrelation", lags=3)
        assert result.success
        assert "lag_1" in result.data["acf"]

    def test_summary(self):
        returns = [0.01, -0.02, 0.03, 0.01, -0.01]
        tool = StatisticsTool()
        result = tool.execute(returns=returns, test="summary")
        assert result.success
        assert "mean" in result.data
        assert "skewness" in result.data

    def test_too_few_observations(self):
        tool = StatisticsTool()
        result = tool.execute(returns=[0.01, 0.02], test="t_test")
        assert not result.success
