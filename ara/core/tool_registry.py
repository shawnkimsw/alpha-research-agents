from __future__ import annotations

import importlib
import json
import logging
from typing import Any

from ara.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def register_from_config(self, module: str, class_name: str, **params: Any) -> None:
        mod = importlib.import_module(module)
        cls = getattr(mod, class_name)
        if not issubclass(cls, BaseTool):
            raise TypeError(f"{class_name} is not a BaseTool subclass")
        tool = cls(**params)
        self.register(tool)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def execute(self, name: str, arguments: str | dict) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(success=False, data=None, error=f"unknown tool: {name}")

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as e:
                return ToolResult(success=False, data=None, error=f"invalid JSON: {e}")

        try:
            return tool.execute(**arguments)
        except Exception as e:
            logger.exception(f"tool '{name}' failed")
            return ToolResult(success=False, data=None, error=str(e))

    def get_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        tools = tool_names or list(self._tools.keys())
        schemas = []
        for name in tools:
            tool = self._tools.get(name)
            if tool:
                schemas.append(tool.to_openai_schema())
        return schemas

    @property
    def available_tools(self) -> list[str]:
        return list(self._tools.keys())
