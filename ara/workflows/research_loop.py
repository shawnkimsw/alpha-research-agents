from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ara.agents.codegen import CodeGenAgent
from ara.agents.critic import CriticAgent
from ara.agents.hypothesis import HypothesisAgent
from ara.agents.literature import LiteratureAgent
from ara.core.config import AgentConfig, ResearchConfig
from ara.core.llm import LLMClient
from ara.core.orchestrator import AgentState, ResearchSession
from ara.core.output import OutputManager
from ara.core.tool_registry import ToolRegistry
from ara.engine.backtest import BacktestResult, BacktestRunner
from ara.engine.criteria import ConvergenceCriteria, ConvergenceResult
from ara.engine.hpo import HPOConfig, HPOEngine, HPOResult
from ara.engine.signal import BaseFactor, BaseSignal, SignalOutput
from ara.engine.validator import CodeValidator, ValidationResult
from ara.workflows.base import BaseWorkflow

logger = logging.getLogger(__name__)


@dataclass
class IterationResult:
    iteration: int
    hypothesis: str = ""
    literature: str = ""
    generated_code: str = ""
    validation: ValidationResult | None = None
    hpo_result: HPOResult | None = None
    backtest_result: BacktestResult | None = None
    convergence: ConvergenceResult | None = None
    critic_feedback: str = ""
    duration_s: float = 0.0

    @property
    def converged(self) -> bool:
        return self.convergence is not None and self.convergence.converged

    def summary(self) -> str:
        lines = [f"=== Iteration {self.iteration} ==="]
        if self.validation:
            lines.append(f"Validation: {'PASS' if self.validation.valid else 'FAIL'}")
        if self.hpo_result:
            lines.append(f"HPO best score: {self.hpo_result.best_score:.4f}")
        if self.backtest_result:
            lines.append(f"Sharpe: {self.backtest_result.sharpe:.4f}")
            lines.append(f"IC-IR: {self.backtest_result.ic_ir:.4f}")
        if self.convergence:
            lines.append(f"Convergence: {self.convergence.score:.1f}/10")
            lines.append(f"Converged: {self.convergence.converged}")
        lines.append(f"Duration: {self.duration_s:.1f}s")
        return "\n".join(lines)


@dataclass
class LoopResult:
    query: str
    iterations: list[IterationResult] = field(default_factory=list)
    converged: bool = False
    best_iteration: int = -1
    best_code: str = ""
    best_params: dict[str, Any] = field(default_factory=dict)
    best_metrics: dict[str, Any] = field(default_factory=dict)
    total_duration_s: float = 0.0

    def summary(self) -> str:
        lines = [
            f"Research Loop: {'CONVERGED' if self.converged else 'NOT CONVERGED'}",
            f"Total iterations: {len(self.iterations)}",
            f"Best iteration: {self.best_iteration}",
            f"Total duration: {self.total_duration_s:.1f}s",
        ]
        if self.best_metrics:
            lines.append(f"Best Sharpe: {self.best_metrics.get('sharpe', 0):.4f}")
            lines.append(f"Best IC-IR: {self.best_metrics.get('ic_ir', 0):.4f}")
        return "\n".join(lines)


class ResearchLoop(BaseWorkflow):
    """Fully autonomous alpha research loop.

    Runs end-to-end without human intervention:
      1. Generate hypothesis from research query + prior feedback
      2. Review literature via RAG retrieval
      3. Generate signal/factor code
      4. Validate generated code (syntax, structure, safety, runtime)
      5. Run HPO to optimize signal parameters
      6. Backtest with optimized parameters
      7. Evaluate convergence criteria
      8. If not converged: critic feedback → loop back to step 1

    The loop self-heals by feeding quantitative convergence feedback and
    qualitative critic analysis back as context for the next iteration.
    """

    STAGES = [
        "hypothesis",
        "literature",
        "codegen",
        "validation",
        "hpo",
        "backtest",
        "convergence",
        "critic",
    ]

    def __init__(
        self,
        config: ResearchConfig,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
        max_iterations: int = 10,
        convergence_criteria: ConvergenceCriteria | None = None,
        framework_path: str | Path | None = None,
        data_paths: dict[str, str] | None = None,
        hpo_config: HPOConfig | None = None,
        test_data: pd.DataFrame | None = None,
        output_dir: str = "outputs",
    ) -> None:
        super().__init__(config, llm, tools)
        self.max_iterations = max_iterations
        self.criteria = convergence_criteria or ConvergenceCriteria()
        self.validator = CodeValidator()
        self.backtest_runner = BacktestRunner(
            framework_path=framework_path,
            data_paths=data_paths or {},
        )
        self.hpo_config = hpo_config
        self.test_data = test_data
        self.output_manager = OutputManager(output_dir)

        self._hypothesis_agent = HypothesisAgent(llm=self.llm, tools=self.tools)
        self._literature_agent = LiteratureAgent(llm=self.llm, tools=self.tools)
        self._codegen_agent = CodeGenAgent(llm=self.llm, tools=self.tools)
        self._critic_agent = CriticAgent(llm=self.llm, tools=self.tools)

    @property
    def stages(self) -> list[str]:
        return self.STAGES

    def run(self, query: str) -> ResearchSession:
        """Execute the full autonomous research loop.

        Returns a ResearchSession populated with all iteration data.
        The loop runs until convergence criteria are met or max_iterations
        is reached, with no human intervention.
        """
        loop_result = self._run_loop(query)
        return self._build_session(query, loop_result)

    def run_loop(self, query: str) -> LoopResult:
        """Execute the loop and return the detailed LoopResult."""
        return self._run_loop(query)

    def _run_loop(self, query: str) -> LoopResult:
        start_time = time.time()
        result = LoopResult(query=query)
        shared_context: list[dict[str, Any]] = []
        best_score = -float("inf")

        logger.info(f"starting autonomous research loop: '{query}'")
        logger.info(f"max iterations: {self.max_iterations}")

        for i in range(1, self.max_iterations + 1):
            logger.info(f"--- iteration {i}/{self.max_iterations} ---")
            iter_start = time.time()

            iteration = self._run_iteration(i, query, shared_context)
            iteration.duration_s = time.time() - iter_start
            result.iterations.append(iteration)

            if iteration.convergence and iteration.convergence.score > best_score:
                best_score = iteration.convergence.score
                result.best_iteration = i
                result.best_code = iteration.generated_code
                if iteration.hpo_result:
                    result.best_params = iteration.hpo_result.best_params
                if iteration.backtest_result:
                    result.best_metrics = iteration.backtest_result.to_dict()

            logger.info(iteration.summary())

            if iteration.converged:
                logger.info(f"convergence achieved at iteration {i}")
                result.converged = True
                break

            if i < self.max_iterations:
                logger.info("not converged — feeding back for next iteration")

        result.total_duration_s = time.time() - start_time
        logger.info(result.summary())
        return result

    def _run_iteration(
        self,
        iteration: int,
        query: str,
        shared_context: list[dict[str, Any]],
    ) -> IterationResult:
        ir = IterationResult(iteration=iteration)

        # --- Stage 1: Hypothesis ---
        logger.info("[hypothesis] generating...")
        try:
            ir.hypothesis = self._hypothesis_agent.run(query, shared_context)
        except Exception as e:
            logger.error(f"[hypothesis] failed: {e}")
            ir.hypothesis = f"Hypothesis generation failed: {e}"
        shared_context.append({
            "agent": "hypothesis",
            "role": "hypothesis_generator",
            "response": ir.hypothesis,
            "iteration": iteration,
        })

        # --- Stage 2: Literature review ---
        logger.info("[literature] reviewing...")
        try:
            ir.literature = self._literature_agent.run(query, shared_context)
        except Exception as e:
            logger.error(f"[literature] failed: {e}")
            ir.literature = f"Literature review failed: {e}"
        shared_context.append({
            "agent": "literature",
            "role": "literature_reviewer",
            "response": ir.literature,
            "iteration": iteration,
        })

        # --- Stage 3: Code generation ---
        logger.info("[codegen] generating signal code...")
        try:
            raw_response = self._codegen_agent.run(query, shared_context)
            ir.generated_code = CodeGenAgent.extract_code(raw_response)
        except Exception as e:
            logger.error(f"[codegen] failed: {e}")
            ir.generated_code = ""
            ir.validation = ValidationResult(valid=False, errors=[f"code generation failed: {e}"])
            shared_context.append({
                "agent": "codegen",
                "role": "convergence_feedback",
                "response": f"CODE GENERATION FAILED (iteration {iteration}): {e}",
                "iteration": iteration,
            })
            return ir

        # --- Stage 4: Validation ---
        logger.info("[validation] validating generated code...")
        ir.validation = self.validator.validate(
            ir.generated_code,
            module_type="signal",
            test_data=self.test_data,
        )
        if not ir.validation.valid:
            logger.warning(f"[validation] FAILED: {ir.validation.errors}")
            shared_context.append({
                "agent": "validator",
                "role": "convergence_feedback",
                "response": (
                    f"CODE VALIDATION FAILED (iteration {iteration}):\n"
                    + ir.validation.summary()
                    + "\nFix the errors and regenerate."
                ),
                "iteration": iteration,
            })
            return ir

        logger.info("[validation] passed")
        shared_context.append({
            "agent": "codegen",
            "role": "code_generator",
            "response": ir.generated_code[:2000],
            "iteration": iteration,
        })

        # --- Stage 5: HPO ---
        ir.hpo_result = self._run_hpo(ir.generated_code)
        if ir.hpo_result is None or (ir.hpo_result.n_completed > 0 and not ir.hpo_result.best_params):
            shared_context.append({
                "agent": "hpo",
                "role": "convergence_feedback",
                "response": (
                    f"HPO FAILED (iteration {iteration}). "
                    "All trials returned errors — signal crashes during optimization. "
                    "Check parameter ranges, runtime stability, and signal output shape."
                ),
                "iteration": iteration,
            })
            return ir

        logger.info(f"[hpo] best score: {ir.hpo_result.best_score:.4f}")

        # --- Stage 6: Backtest with best params ---
        ir.backtest_result = self._run_backtest(ir.generated_code, ir.hpo_result.best_params)
        if ir.backtest_result is None or not ir.backtest_result.has_metrics:
            shared_context.append({
                "agent": "backtest",
                "role": "convergence_feedback",
                "response": (
                    f"BACKTEST FAILED (iteration {iteration}). "
                    "Signal produced no valid returns. "
                    "Ensure weights are properly computed and normalized."
                ),
                "iteration": iteration,
            })
            return ir

        logger.info(f"[backtest] sharpe={ir.backtest_result.sharpe:.4f}")

        # --- Stage 7: Convergence check ---
        metrics = ir.backtest_result.to_dict()
        ir.convergence = self.criteria.evaluate(metrics)
        logger.info(f"[convergence] score={ir.convergence.score:.1f}, converged={ir.convergence.converged}")

        if ir.convergence.converged:
            shared_context.append({
                "agent": "convergence",
                "role": "convergence_feedback",
                "response": "CONVERGENCE ACHIEVED — all quantitative gates passed.",
                "iteration": iteration,
            })
            return ir

        # --- Stage 8: Critic feedback ---
        logger.info("[critic] generating feedback...")
        convergence_feedback = self.criteria.feedback_for_agents(ir.convergence)
        shared_context.append({
            "agent": "convergence",
            "role": "convergence_feedback",
            "response": convergence_feedback,
            "iteration": iteration,
        })

        all_findings = self._format_iteration_findings(ir, convergence_feedback)
        shared_context.append({
            "agent": "backtest",
            "role": "backtest_results",
            "response": ir.backtest_result.summary(),
            "iteration": iteration,
        })

        try:
            ir.critic_feedback = self._critic_agent.run(query, shared_context)
        except Exception as e:
            logger.error(f"[critic] failed: {e}")
            ir.critic_feedback = (
                f"Critic failed: {e}. "
                "Focus on the convergence feedback above for next iteration."
            )
        shared_context.append({
            "agent": "critic",
            "role": "critic",
            "response": ir.critic_feedback,
            "iteration": iteration,
        })

        return ir

    def _run_hpo(self, code: str) -> HPOResult | None:
        if self.hpo_config is None:
            logger.warning("[hpo] no HPO config — skipping optimization")
            return HPOResult(
                best_params={}, best_score=0.0, n_trials=0, n_completed=0,
            )

        try:
            engine = HPOEngine(self.hpo_config)

            def objective(params: dict[str, Any]) -> float:
                return self._evaluate_signal(code, params)

            return engine.run(objective)
        except Exception as e:
            logger.error(f"[hpo] failed: {e}")
            return None

    def _evaluate_signal(self, code: str, params: dict[str, Any]) -> float:
        """Instantiate signal with params, generate weights, run backtest.

        Returns a score to maximize (IC-IR by default, configurable via HPOConfig).
        Returns -9999 on failure.
        """
        try:
            module = self.validator._try_load(
                code, ValidationResult(valid=True)
            )
            if module is None:
                return -9999

            cls = self.validator._find_class(module, "signal")
            if cls is None:
                return -9999

            instance = cls(params)

            if self.test_data is None:
                return -9999

            factors = {"price": self.test_data}
            output = instance.generate(factors, self.test_data)

            if isinstance(output, SignalOutput):
                weights = output.weights
            elif isinstance(output, pd.DataFrame):
                weights = output
            else:
                return -9999

            config = {
                "_precomputed_weights": weights,
                "_precomputed_prices": self.test_data,
                "global_config": {
                    "commission": 0.001,
                    "slippage": 0.0005,
                },
            }
            result = self.backtest_runner.run_from_config(config)

            objective = self.hpo_config.objective if self.hpo_config else "ic_ir"
            return getattr(result, objective, result.ic_ir)

        except Exception as e:
            logger.debug(f"[hpo objective] error: {e}")
            return -9999

    def _run_backtest(
        self, code: str, params: dict[str, Any]
    ) -> BacktestResult | None:
        """Run a full backtest with the given params after HPO."""
        try:
            module = self.validator._try_load(
                code, ValidationResult(valid=True)
            )
            if module is None:
                return None

            cls = self.validator._find_class(module, "signal")
            if cls is None:
                return None

            instance = cls(params)

            if self.test_data is None:
                return None

            factors = {"price": self.test_data}
            output = instance.generate(factors, self.test_data)

            if isinstance(output, SignalOutput):
                weights = output.weights
            elif isinstance(output, pd.DataFrame):
                weights = output
            else:
                return None

            if self.backtest_runner.framework_path:
                config = self._build_framework_config(code, params)
                return self.backtest_runner.run_from_config(config)

            config = {
                "_precomputed_weights": weights,
                "_precomputed_prices": self.test_data,
                "global_config": {
                    "commission": 0.001,
                    "slippage": 0.0005,
                },
            }
            return self.backtest_runner.run_from_config(config)

        except Exception as e:
            logger.error(f"[backtest] failed: {e}")
            return None

    def _build_framework_config(
        self, code: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Build a strategy config dict compatible with the external framework."""
        return {
            "global_config": {
                "start": "2018-01-01",
                "end": "2024-01-01",
                "commission": 0.001,
                "slippage": 0.0005,
            },
            "signal_config": {
                "code": code,
                "params": params,
            },
        }

    @staticmethod
    def _format_iteration_findings(
        ir: IterationResult, convergence_feedback: str
    ) -> str:
        parts = []
        parts.append(f"HYPOTHESIS:\n{ir.hypothesis[:1000]}")
        parts.append(f"\nLITERATURE:\n{ir.literature[:1000]}")
        if ir.backtest_result:
            parts.append(f"\nBACKTEST RESULTS:\n{ir.backtest_result.summary()}")
        if ir.hpo_result:
            parts.append(f"\nHPO RESULTS:\n{ir.hpo_result.summary()}")
        parts.append(f"\nCONVERGENCE FEEDBACK:\n{convergence_feedback}")
        return "\n".join(parts)

    def _build_session(self, query: str, loop_result: LoopResult) -> ResearchSession:
        """Convert a LoopResult into a ResearchSession for output persistence."""
        session = ResearchSession(config=self.config)

        for ir in loop_result.iterations:
            for role, content in [
                ("hypothesis_generator", ir.hypothesis),
                ("literature_reviewer", ir.literature),
                ("code_generator", ir.generated_code),
                ("critic", ir.critic_feedback),
            ]:
                if content:
                    session.shared_context.append({
                        "agent": role,
                        "role": role,
                        "response": content,
                        "iteration": ir.iteration,
                    })

        report_lines = [
            loop_result.summary(),
            "",
            "=" * 60,
        ]
        if loop_result.best_iteration >= 0:
            best_ir = loop_result.iterations[loop_result.best_iteration - 1]
            report_lines.append(f"\nBest iteration ({loop_result.best_iteration}):")
            report_lines.append(best_ir.summary())
            if best_ir.backtest_result:
                report_lines.append(f"\n{best_ir.backtest_result.summary()}")
            report_lines.append(f"\nBest parameters: {json.dumps(loop_result.best_params, indent=2)}")
            report_lines.append(f"\nGenerated code:\n{loop_result.best_code}")

        session.final_report = "\n".join(report_lines)
        return session
