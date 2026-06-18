from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False


@dataclass
class HPOConfig:
    search_space: dict[str, list[Any]]
    n_trials: int = 100
    seed: int = 42
    early_stop_patience: int = 20
    min_trials_before_stop: int = 30
    objective: str = "ic_ir"
    periods: list[tuple[str, str]] | None = None


@dataclass
class HPOResult:
    best_params: dict[str, Any]
    best_score: float
    n_trials: int
    n_completed: int
    all_scores: list[float] = field(default_factory=list)
    period_scores: dict[str, float] = field(default_factory=dict)
    top_trials: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "HPO Results",
            "=" * 40,
            f"  Best score: {self.best_score:.4f}",
            f"  Trials: {self.n_completed}/{self.n_trials}",
            f"  Best params: {self.best_params}",
        ]
        if self.period_scores:
            lines.append("  Per-period:")
            for k, v in sorted(self.period_scores.items()):
                lines.append(f"    {k}: {v:.4f}")
        return "\n".join(lines)


class _EarlyStopping:
    def __init__(self, patience: int, min_trials: int) -> None:
        self.patience = patience
        self.min_trials = min_trials
        self._best = float("inf")
        self._no_improve = 0

    def __call__(self, study: Any, trial: Any) -> None:
        if trial.value is None or trial.value >= 9000:
            return
        if trial.value < self._best:
            self._best = trial.value
            self._no_improve = 0
        else:
            self._no_improve += 1

        completed = sum(
            1 for t in study.trials
            if t.state.name == "COMPLETE" and t.value < 9000
        )
        if completed >= self.min_trials and self._no_improve >= self.patience:
            logger.info(f"early stopping: no improvement for {self.patience} trials")
            study.stop()


class HPOEngine:
    """Optuna-based hyperparameter optimization for signal parameters.

    Accepts any objective function that takes a parameter dict and returns
    a score to maximize. Designed to work with the backtest engine: the
    caller constructs an objective that builds a signal, runs backtest,
    and returns IC-IR or Sharpe.
    """

    def __init__(self, config: HPOConfig) -> None:
        if not HAS_OPTUNA:
            raise ImportError("optuna is required for HPO: pip install optuna")
        self.config = config

    def run(self, objective_fn: Callable[[dict[str, Any]], float]) -> HPOResult:
        """Run optimization.

        Args:
            objective_fn: Takes a params dict, returns a score to MAXIMIZE.
                          Should return -9999 on failure.
        """
        sampler = optuna.samplers.TPESampler(seed=self.config.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def _objective(trial: Any) -> float:
            params = {
                k: trial.suggest_categorical(k, v)
                for k, v in self.config.search_space.items()
            }
            score = objective_fn(params)
            if score <= -9000:
                return -9999
            return score

        early_stop = _EarlyStopping(
            patience=self.config.early_stop_patience,
            min_trials=self.config.min_trials_before_stop,
        )

        study.optimize(
            _objective,
            n_trials=self.config.n_trials,
            callbacks=[early_stop],
        )

        completed = [
            t for t in study.trials
            if t.state.name == "COMPLETE" and t.value > -9000
        ]
        all_scores = [t.value for t in completed]
        sorted_trials = sorted(completed, key=lambda t: t.value, reverse=True)

        top_trials = []
        for t in sorted_trials[:10]:
            top_trials.append({
                "params": dict(t.params),
                "score": round(t.value, 4),
                "trial_number": t.number,
                "attrs": dict(t.user_attrs),
            })

        best = study.best_trial if study.best_trial else None
        if best and best.value <= -9000:
            best = None

        period_scores = {}
        if best:
            for k, v in best.user_attrs.items():
                if v is not None:
                    period_scores[k] = round(float(v), 4)

        return HPOResult(
            best_params=dict(best.params) if best else {},
            best_score=round(best.value, 4) if best else 0.0,
            n_trials=self.config.n_trials,
            n_completed=len(completed),
            all_scores=[round(s, 4) for s in all_scores],
            period_scores=period_scores,
            top_trials=top_trials,
        )
