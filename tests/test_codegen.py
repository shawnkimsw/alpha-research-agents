from ara.agents.codegen import CodeGenAgent
from ara.prompts.codegen import SYSTEM


class TestCodeGenAgent:
    def test_init_defaults(self):
        agent = CodeGenAgent.__new__(CodeGenAgent)
        agent.__dict__["config"] = None
        a = CodeGenAgent()
        assert a.config.name == "codegen"
        assert a.config.role == "code_generator"
        assert a.config.system_prompt == SYSTEM

    def test_build_prompt_from_query(self):
        agent = CodeGenAgent()
        prompt = agent.build_prompt("momentum signal", [])
        assert "momentum signal" in prompt

    def test_build_prompt_with_hypothesis_context(self):
        agent = CodeGenAgent()
        context = [
            {
                "role": "hypothesis_generator",
                "response": "MECHANISM: cross-sectional mean reversion\nThe signal captures...",
            },
        ]
        prompt = agent.build_prompt("test", context)
        assert "cross-sectional mean reversion" in prompt

    def test_build_prompt_with_feedback(self):
        agent = CodeGenAgent()
        context = [
            {
                "role": "critic",
                "response": "Sharpe was below threshold. Consider longer lookback.",
            },
        ]
        prompt = agent.build_prompt("test", context)
        assert "PREVIOUS ITERATION FEEDBACK" in prompt
        assert "Sharpe was below threshold" in prompt

    def test_build_prompt_with_literature(self):
        agent = CodeGenAgent()
        context = [
            {
                "role": "literature_reviewer",
                "response": "Jegadeesh and Titman 1993 show momentum profits.",
            },
        ]
        prompt = agent.build_prompt("test", context)
        assert "LITERATURE CONTEXT" in prompt
        assert "Jegadeesh" in prompt

    def test_extract_code_from_fenced(self):
        response = "Here is the code:\n```python\nclass Foo:\n    pass\n```\nDone."
        code = CodeGenAgent.extract_code(response)
        assert "class Foo:" in code
        assert "```" not in code

    def test_extract_code_from_plain(self):
        response = "import numpy\nclass Bar:\n    def compute(self):\n        pass"
        code = CodeGenAgent.extract_code(response)
        assert "import numpy" in code
        assert "class Bar:" in code

    def test_extract_code_fallback(self):
        response = "No code here at all, just text."
        code = CodeGenAgent.extract_code(response)
        assert code == response.strip()
