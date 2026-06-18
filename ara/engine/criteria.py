from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConvergenceResult:
    converged: bool
    score: float
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> str:
        status = "CONVERGED" if self.converged else "NOT CONVERGED"
        lines = [f"{status} (score={self.score:.2f})"]
        for check, passed in self.checks.items():
            mark = "PASS" if passed else "FAIL"
            lines.append(f"  [{mark}] {check}")
        for reason in self.reasons:
            lines.append(f"  -> {reason}")
        return "\n".join(lines)


class ConvergenceCriteria:
    """Quantitative gates that determine whether a research iteration
    has produced a viable signal.

    All thresholds are configurable. The default values represent
    conservative standards for production-grade alpha signals.
    """

    def __init__(
        self,
        min_sharpe: float = 0.5,
        min_ic_tstat: float = 2.0,
        min_ic_ir: float = 0.3,
        max_drawdown: float = -0.3,
        min_hit_rate: float = 0.52,
        max_turnover: float = 5.0,
        require_all_periods: bool = True,
        min_period_sharpe: float = 0.0,
    ) -> None:
        self.min_sharpe = min_sharpe
        self.min_ic_tstat = min_ic_tstat
        self.min_ic_ir = min_ic_ir
        self.max_drawdown = max_drawdown
        self.min_hit_rate = min_hit_rate
        self.max_turnover = max_turnover
        self.require_all_periods = require_all_periods
        self.min_period_sharpe = min_period_sharpe

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def evaluate(self, metrics: dict[str, Any]) -> ConvergenceResult:
        checks = {}
        reasons = []

        sharpe = self._safe_float(metrics.get("sharpe"))
        checks["sharpe >= {:.2f}".format(self.min_sharpe)] = sharpe >= self.min_sharpe
        if sharpe < self.min_sharpe:
            reasons.append(f"Sharpe {sharpe:.4f} below threshold {self.min_sharpe}")

        ic_tstat = self._safe_float(metrics.get("ic_tstat"))
        checks["ic_tstat >= {:.1f}".format(self.min_ic_tstat)] = ic_tstat >= self.min_ic_tstat
        if ic_tstat < self.min_ic_tstat:
            reasons.append(f"IC t-stat {ic_tstat:.4f} below threshold {self.min_ic_tstat}")

        ic_ir = self._safe_float(metrics.get("ic_ir"))
        checks["ic_ir >= {:.2f}".format(self.min_ic_ir)] = ic_ir >= self.min_ic_ir
        if ic_ir < self.min_ic_ir:
            reasons.append(f"IC-IR {ic_ir:.4f} below threshold {self.min_ic_ir}")

        max_dd = self._safe_float(metrics.get("max_drawdown"))
        checks["max_dd >= {:.2f}".format(self.max_drawdown)] = max_dd >= self.max_drawdown
        if max_dd < self.max_drawdown:
            reasons.append(f"Max drawdown {max_dd:.4f} worse than limit {self.max_drawdown}")

        hit_rate = self._safe_float(metrics.get("ic_hit_rate"))
        checks["hit_rate >= {:.2f}".format(self.min_hit_rate)] = hit_rate >= self.min_hit_rate
        if hit_rate < self.min_hit_rate:
            reasons.append(f"IC hit rate {hit_rate:.4f} below threshold {self.min_hit_rate}")

        turnover = self._safe_float(metrics.get("turnover"))
        checks["turnover <= {:.1f}".format(self.max_turnover)] = turnover <= self.max_turnover
        if turnover > self.max_turnover:
            reasons.append(f"Turnover {turnover:.4f} above limit {self.max_turnover}")

        period_sharpes = metrics.get("period_sharpes") or {}
        if self.require_all_periods and period_sharpes:
            safe_vals = {k: self._safe_float(v) for k, v in period_sharpes.items()}
            all_positive = all(v >= self.min_period_sharpe for v in safe_vals.values())
            checks["all periods >= {:.2f}".format(self.min_period_sharpe)] = all_positive
            if not all_positive:
                bad = {k: v for k, v in safe_vals.items() if v < self.min_period_sharpe}
                reasons.append(f"Negative period Sharpes: {bad}")

        converged = all(checks.values())
        passed_count = sum(1 for v in checks.values() if v)
        total = max(len(checks), 1)
        score = passed_count / total * 10.0

        return ConvergenceResult(
            converged=converged,
            score=round(score, 2),
            checks=checks,
            reasons=reasons,
        )

    def feedback_for_agents(self, result: ConvergenceResult) -> str:
        """Generate structured feedback string for the next iteration's context."""
        if result.converged:
            return "CONVERGENCE ACHIEVED — all criteria passed."

        lines = [
            "CONVERGENCE NOT MET — iteration feedback:",
            f"Score: {result.score}/10.0",
            "",
            "Failed checks:",
        ]
        for check, passed in result.checks.items():
            if not passed:
                lines.append(f"  - {check}")
        lines.append("")
        lines.append("Specific issues to address:")
        for reason in result.reasons:
            lines.append(f"  - {reason}")
        lines.append("")
        lines.append(
            "Next iteration should focus on the weakest metrics. "
            "Consider: different signal construction, parameter ranges, "
            "turnover controls, or alternative economic mechanisms."
        )
        return "\n".join(lines)
