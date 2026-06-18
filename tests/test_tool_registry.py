from ara.core.tool_registry import ToolRegistry
from ara.tools.retrieval import RetrievalTool


class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()

    def test_register_and_get(self):
        tool = RetrievalTool()
        self.registry.register(tool)
        assert self.registry.get("retrieval") is tool

    def test_get_unknown(self):
        assert self.registry.get("unknown") is None

    def test_execute_unknown_tool(self):
        result = self.registry.execute("nonexistent", {})
        assert not result.success
        assert "unknown tool" in result.error

    def test_get_schemas(self):
        self.registry.register(RetrievalTool())
        schemas = self.registry.get_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "retrieval"

    def test_get_schemas_filtered(self):
        self.registry.register(RetrievalTool())
        schemas = self.registry.get_schemas(["retrieval"])
        assert len(schemas) == 1

    def test_available_tools(self):
        self.registry.register(RetrievalTool())
        assert "retrieval" in self.registry.available_tools

    def test_register_from_config(self):
        self.registry.register_from_config(
            "ara.tools.retrieval", "RetrievalTool"
        )
        assert self.registry.get("retrieval") is not None
