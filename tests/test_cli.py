from ara.cli import build_tool_registry, setup_logging


class TestBuildToolRegistry:
    def test_default_tools(self):
        registry = build_tool_registry()
        names = registry.available_tools
        assert "retrieval" in names

    def test_with_config(self):
        from ara.core.config import AgentConfig, ResearchConfig
        config = ResearchConfig(
            name="test",
            agents=[AgentConfig(name="a", role="r")],
        )
        registry = build_tool_registry(config)
        assert len(registry.available_tools) >= 1


class TestSetupLogging:
    def test_no_error(self):
        setup_logging(verbose=False)
        setup_logging(verbose=True)
