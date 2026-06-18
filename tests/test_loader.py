import tempfile
from pathlib import Path

import pytest

from ara.core.loader import load_config


class TestLoadConfig:
    def test_valid_config(self):
        content = """
name: test_research
provider: openai
agents:
  - name: hyp
    role: hypothesis_generator
    temperature: 0.8
  - name: critic
    role: critic
    temperature: 0.3
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name

        config = load_config(path)
        assert config.name == "test_research"
        assert len(config.agents) == 2
        assert config.agents[0].temperature == 0.8
        Path(path).unlink()

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_invalid_yaml_type(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("just a string")
            path = f.name

        with pytest.raises(ValueError, match="YAML mapping"):
            load_config(path)
        Path(path).unlink()

    def test_missing_required_fields(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("name: test\n")
            path = f.name

        with pytest.raises(Exception):
            load_config(path)
        Path(path).unlink()

    def test_full_config_with_tools(self):
        content = """
name: full_research
provider: anthropic
agents:
  - name: hyp
    role: hypothesis_generator
    model: claude-sonnet-4-20250514
tools:
  - name: custom
    module: ara.tools.retrieval
    class_name: RetrievalTool
    params: {}
output_dir: /tmp/research
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name

        config = load_config(path)
        assert config.provider == "anthropic"
        assert len(config.tools) == 1
        assert config.output_dir == "/tmp/research"
        Path(path).unlink()
