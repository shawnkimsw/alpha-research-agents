from __future__ import annotations

import re
from typing import Any

from ara.agents.base import BaseAgent
from ara.core.config import AgentConfig
from ara.core.llm import LLMClient
from ara.core.tool_registry import ToolRegistry
from ara.prompts.codegen import SYSTEM, format_prompt


class CodeGenAgent(BaseAgent):
    """Generates factor/signal Python code from a hypothesis and its context.

    The agent produces code that conforms to the BaseFactor/BaseSignal contract,
    ready for validation and HPO. On subsequent iterations, it receives critique
    feedback and previous code to improve upon.
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        llm: LLMClient | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        config = config or AgentConfig(
            name="codegen",
            role="code_generator",
            system_prompt=SYSTEM,
            temperature=0.2,
        )
        if not config.system_prompt:
            config = config.model_copy(update={"system_prompt": SYSTEM})
        super().__init__(config, llm or LLMClient(), tools or ToolRegistry())

    def build_prompt(self, query: str, context: list[dict[str, Any]]) -> str:
        hypothesis = ""
        mechanism = ""
        literature = ""
        feedback = ""
        params = ""

        for c in context:
            role = c.get("role", "")
            response = c.get("response", "")

            if role == "hypothesis_generator":
                hypothesis = response[:1500]
                for line in response.split("\n"):
                    if line.strip().upper().startswith("MECHANISM"):
                        mechanism = line.split(":", 1)[-1].strip()
                        break

            elif role == "literature_reviewer":
                literature = response[:1500]

            elif role in ("critic", "convergence_feedback"):
                feedback = response[:2000]

            elif role == "parameter_suggestion":
                params = response[:500]

        if not hypothesis:
            hypothesis = query

        return format_prompt(
            hypothesis=hypothesis,
            mechanism=mechanism or "Not specified",
            module_type="signal",
            literature_context=literature,
            feedback_context=feedback,
            suggested_params=params,
        )

    @staticmethod
    def extract_code(response: str) -> str:
        """Extract Python code from LLM response, stripping markdown fences."""
        fence_pattern = r"```(?:python)?\s*\n(.*?)```"
        matches = re.findall(fence_pattern, response, re.DOTALL)
        if matches:
            return matches[0].strip()

        lines = response.strip().split("\n")
        code_lines = []
        in_code = False
        for line in lines:
            if line.strip().startswith(("import ", "from ", "class ", "def ")):
                in_code = True
            if in_code:
                code_lines.append(line)

        return "\n".join(code_lines).strip() if code_lines else response.strip()
