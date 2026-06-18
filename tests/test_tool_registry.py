import pytest

from ara.core.tool_registry import ToolRegistry
from ara.tools.market_data import MarketDataTool
from ara.tools.screener import ScreenerTool
from ara.tools.statistics import StatisticsTool


class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()

    def test_register_and_get(self):
        tool = MarketDataTool()
        self.registry.register(tool)
        assert self.registry.get("market_data") is tool

    def test_get_unknown(self):
        assert self.registry.get("unknown") is None

    def test_execute(self):
        self.registry.register(ScreenerTool())
        result = self.registry.execute(
            "screener",
            {"tickers": ["AAPL", "MSFT"], "metric": "momentum"},
        )
        assert result.success

    def test_execute_unknown_tool(self):
        result = self.registry.execute("nonexistent", {})
        assert not result.success
        assert "unknown tool" in result.error

    def test_execute_json_string(self):
        self.registry.register(StatisticsTool())
        result = self.registry.execute(
            "statistics",
            '{"returns": [0.01, -0.02, 0.03, 0.01, -0.01], "test": "summary"}',
        )
        assert result.success

    def test_execute_invalid_json(self):
        self.registry.register(StatisticsTool())
        result = self.registry.execute("statistics", "not json")
        assert not result.success

    def test_get_schemas(self):
        self.registry.register(MarketDataTool())
        self.registry.register(ScreenerTool())
        schemas = self.registry.get_schemas()
        assert len(schemas) == 2
        names = {s["function"]["name"] for s in schemas}
        assert names == {"market_data", "screener"}

    def test_get_schemas_filtered(self):
        self.registry.register(MarketDataTool())
        self.registry.register(ScreenerTool())
        schemas = self.registry.get_schemas(["market_data"])
        assert len(schemas) == 1

    def test_available_tools(self):
        self.registry.register(MarketDataTool())
        self.registry.register(ScreenerTool())
        assert set(self.registry.available_tools) == {"market_data", "screener"}

    def test_register_from_config(self):
        self.registry.register_from_config(
            "ara.tools.market_data", "MarketDataTool"
        )
        assert self.registry.get("market_data") is not None
