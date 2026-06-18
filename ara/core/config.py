from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator


class ToolConfig(BaseModel):
    name: str
    module: str
    class_name: str
    params: dict[str, Any] = {}


class AgentConfig(BaseModel):
    name: str
    role: str
    model: str = "gpt-4o"
    temperature: float = 0.7
    max_tokens: int = 4096
    system_prompt: str = ""
    tools: list[str] = []

    @field_validator("temperature")
    @classmethod
    def temp_in_range(cls, v: float) -> float:
        if not 0 <= v <= 2:
            raise ValueError("temperature must be in [0, 2]")
        return v


class WorkflowConfig(BaseModel):
    name: str
    description: str = ""
    agents: list[str] = []
    max_rounds: int = 10
    convergence_threshold: float = 0.8


class ResearchConfig(BaseModel):
    name: str
    description: str = ""
    provider: Literal["openai", "anthropic"] = "openai"
    agents: list[AgentConfig]
    tools: list[ToolConfig] = []
    workflow: WorkflowConfig = WorkflowConfig(name="default")
    output_dir: str = "outputs"

    @field_validator("agents")
    @classmethod
    def at_least_one_agent(cls, v: list[AgentConfig]) -> list[AgentConfig]:
        if not v:
            raise ValueError("at least one agent is required")
        return v
