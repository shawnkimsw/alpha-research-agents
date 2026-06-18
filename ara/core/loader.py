from __future__ import annotations

from pathlib import Path

import yaml

from ara.core.config import ResearchConfig


def load_config(path: str | Path) -> ResearchConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"config must be a YAML mapping, got {type(raw).__name__}")

    return ResearchConfig(**raw)
