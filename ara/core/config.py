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


class ConvergenceConfig(BaseModel):
    min_sharpe: float = 0.5
    min_ic_tstat: float = 2.0
    min_ic_ir: float = 0.3
    max_drawdown: float = -0.3
    min_hit_rate: float = 0.52
    max_turnover: float = 5.0
    require_all_periods: bool = True
    min_period_sharpe: float = 0.0


class HPOSearchConfig(BaseModel):
    search_space: dict[str, list[Any]] = {}
    n_trials: int = 100
    seed: int = 42
    early_stop_patience: int = 20
    min_trials_before_stop: int = 30
    objective: str = "ic_ir"


class EngineConfig(BaseModel):
    framework_path: str = ""
    data_paths: dict[str, str] = {}
    convergence: ConvergenceConfig = ConvergenceConfig()
    hpo: HPOSearchConfig = HPOSearchConfig()
    max_iterations: int = 10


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
    engine: EngineConfig = EngineConfig()
    output_dir: str = "outputs"

    @field_validator("agents")
    @classmethod
    def at_least_one_agent(cls, v: list[AgentConfig]) -> list[AgentConfig]:
        if not v:
            raise ValueError("at least one agent is required")
        return v
