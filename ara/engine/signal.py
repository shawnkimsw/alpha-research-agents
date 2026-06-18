from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SignalOutput:
    weights: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    @property
    def n_assets(self) -> int:
        return self.weights.shape[1]

    @property
    def n_periods(self) -> int:
        return self.weights.shape[0]

    def turnover(self) -> pd.Series:
        return self.weights.diff().abs().sum(axis=1).iloc[1:]

    def mean_turnover(self) -> float:
        t = self.turnover()
        return float(t.mean()) if len(t) > 0 else 0.0


class BaseFactor(ABC):
    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    @abstractmethod
    def compute(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Compute factor values from price data.

        Args:
            prices: DataFrame with DatetimeIndex rows and asset columns.

        Returns:
            DataFrame of factor values, same shape as prices (may contain NaN
            during warmup period).
        """
        ...

    @property
    def warmup(self) -> int:
        return self.params.get("warmup", 0)


class BaseSignal(ABC):
    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    @abstractmethod
    def generate(self, factors: dict[str, pd.DataFrame], prices: pd.DataFrame) -> SignalOutput:
        """Generate portfolio weights from factor values.

        Args:
            factors: Mapping of factor name to factor DataFrame.
            prices: Raw price data (DatetimeIndex x assets).

        Returns:
            SignalOutput with weights DataFrame (values between -1 and 1).
        """
        ...

    @staticmethod
    def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
        return df.rank(axis=1, pct=True) * 2 - 1

    @staticmethod
    def vol_scale(
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        target_vol: float,
        lookback: int = 60,
    ) -> pd.DataFrame:
        rolling_vol = returns.rolling(lookback, min_periods=max(lookback // 4, 2)).std() * np.sqrt(252)
        expanding_vol = returns.expanding(min_periods=2).std() * np.sqrt(252)
        rolling_vol = rolling_vol.fillna(expanding_vol)
        scale = target_vol / rolling_vol.clip(lower=1e-6)
        scale = scale.clip(upper=5.0).fillna(1.0)
        return weights * scale

    @staticmethod
    def apply_position_limits(weights: pd.DataFrame, max_weight: float) -> pd.DataFrame:
        return weights.clip(-max_weight, max_weight)
