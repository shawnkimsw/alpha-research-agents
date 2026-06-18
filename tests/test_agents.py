from ara.agents.codegen import CodeGenAgent
from ara.agents.critic import CriticAgent
from ara.agents.hypothesis import HypothesisAgent
from ara.agents.literature import LiteratureAgent
from ara.agents.synthesizer import SynthesizerAgent
from ara.core.message import Role


class TestHypothesisAgent:
    def test_init_defaults(self):
        agent = HypothesisAgent()
        assert agent.name == "hypothesis"
        assert agent.config.role == "hypothesis_generator"
        assert len(agent.messages) == 1
        assert agent.messages[0].role == Role.SYSTEM

    def test_build_prompt(self):
        agent = HypothesisAgent()
        prompt = agent.build_prompt("momentum in crypto", [])
        assert "momentum in crypto" in prompt
        assert "hypotheses" in prompt.lower()

    def test_build_prompt_with_context(self):
        agent = HypothesisAgent()
        ctx = [{"agent": "lit", "response": "prior work shows..."}]
        prompt = agent.build_prompt("test query", ctx)
        assert "prior work" in prompt


class TestLiteratureAgent:
    def test_init_defaults(self):
        agent = LiteratureAgent()
        assert agent.name == "literature"

    def test_build_prompt_with_hypothesis(self):
        agent = LiteratureAgent()
        ctx = [{"agent": "hyp", "role": "hypothesis_generator", "response": "H1: momentum works"}]
        prompt = agent.build_prompt("test", ctx)
        assert "H1" in prompt


class TestCodeGenAgent:
    def test_init_defaults(self):
        agent = CodeGenAgent()
        assert agent.name == "codegen"
        assert agent.config.role == "code_generator"
        assert agent.config.temperature == 0.2

    def test_build_prompt(self):
        agent = CodeGenAgent()
        prompt = agent.build_prompt("momentum signal", [])
        assert "momentum signal" in prompt


class TestCriticAgent:
    def test_init_defaults(self):
        agent = CriticAgent()
        assert agent.config.temperature == 0.3

    def test_build_prompt(self):
        agent = CriticAgent()
        ctx = [{"agent": "quant", "role": "quantitative_analyst", "response": "sharpe = 2.0"}]
        prompt = agent.build_prompt("evaluate", ctx)
        assert "sharpe" in prompt


class TestSynthesizerAgent:
    def test_init_defaults(self):
        agent = SynthesizerAgent()
        assert agent.config.temperature == 0.4

    def test_build_prompt(self):
        agent = SynthesizerAgent()
        ctx = [
            {"agent": "hyp", "role": "hypothesis_generator", "response": "H1"},
            {"agent": "critic", "role": "critic", "response": "weak evidence"},
        ]
        prompt = agent.build_prompt("synthesize", ctx)
        assert "H1" in prompt
        assert "weak evidence" in prompt
