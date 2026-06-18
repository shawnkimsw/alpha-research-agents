from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ara.core.config import ResearchConfig
from ara.core.loader import load_config
from ara.core.output import OutputManager
from ara.core.tool_registry import ToolRegistry
from ara.tools.retrieval import RetrievalTool


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_tool_registry(config: ResearchConfig | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(RetrievalTool())

    if config:
        for tc in config.tools:
            try:
                registry.register_from_config(tc.module, tc.class_name, **tc.params)
            except Exception:
                logging.getLogger(__name__).warning(
                    f"failed to load tool '{tc.name}' from {tc.module}"
                )

    return registry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ara",
        description="Alpha Research Agents — autonomous alpha research loop",
    )
    parser.add_argument("query", help="research query or direction")
    parser.add_argument(
        "-c", "--config", type=Path, default=None,
        help="path to YAML config file",
    )
    parser.add_argument(
        "-o", "--output", type=str, default="outputs",
        help="output directory for reports (default: outputs)",
    )
    parser.add_argument(
        "-m", "--max-iterations", type=int, default=10,
        help="max iterations for the research loop (default: 10)",
    )
    parser.add_argument(
        "-f", "--framework-path", type=str, default=None,
        help="path to external research framework",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="enable debug logging",
    )

    args = parser.parse_args(argv)
    setup_logging(args.verbose)

    logger = logging.getLogger("ara")

    config = None
    if args.config:
        config = load_config(args.config)
        logger.info(f"loaded config: {config.name}")

    if config is None:
        from ara.core.config import AgentConfig, WorkflowConfig
        config = ResearchConfig(
            name="alpha_research",
            agents=[
                AgentConfig(name="hypothesis", role="hypothesis_generator"),
                AgentConfig(name="literature", role="literature_reviewer"),
                AgentConfig(name="codegen", role="code_generator", temperature=0.2),
                AgentConfig(name="critic", role="critic", temperature=0.3),
            ],
            workflow=WorkflowConfig(name="research_loop"),
        )

    tools = build_tool_registry(config)
    logger.info(f"tools available: {tools.available_tools}")

    from ara.engine.criteria import ConvergenceCriteria
    from ara.engine.hpo import HPOConfig
    from ara.workflows.research_loop import ResearchLoop

    ec = config.engine
    criteria = ConvergenceCriteria(
        min_sharpe=ec.convergence.min_sharpe,
        min_ic_tstat=ec.convergence.min_ic_tstat,
        min_ic_ir=ec.convergence.min_ic_ir,
        max_drawdown=ec.convergence.max_drawdown,
        min_hit_rate=ec.convergence.min_hit_rate,
        max_turnover=ec.convergence.max_turnover,
        require_all_periods=ec.convergence.require_all_periods,
        min_period_sharpe=ec.convergence.min_period_sharpe,
    )

    hpo_config = None
    if ec.hpo.search_space:
        hpo_config = HPOConfig(
            search_space=ec.hpo.search_space,
            n_trials=ec.hpo.n_trials,
            seed=ec.hpo.seed,
            early_stop_patience=ec.hpo.early_stop_patience,
            min_trials_before_stop=ec.hpo.min_trials_before_stop,
            objective=ec.hpo.objective,
        )

    fw_path = args.framework_path or ec.framework_path or None
    max_iter = args.max_iterations or ec.max_iterations

    loop = ResearchLoop(
        config=config,
        tools=tools,
        max_iterations=max_iter,
        convergence_criteria=criteria,
        hpo_config=hpo_config,
        framework_path=fw_path,
        data_paths=ec.data_paths,
        output_dir=args.output,
    )

    logger.info(f"starting autonomous research loop (max {args.max_iterations} iterations)")
    session = loop.run(args.query)

    output_mgr = OutputManager(args.output)
    output_dir = output_mgr.save_session(session, args.query)

    print(f"\n{'='*60}")
    print("RESEARCH COMPLETE")
    print(f"{'='*60}")
    print(f"Output saved to: {output_dir}")
    print(f"\n{session.final_report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
