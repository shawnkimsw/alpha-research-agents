from ara.prompts.hypothesis import SYSTEM as HYP_SYSTEM, format_prompt as hyp_format
from ara.prompts.literature import SYSTEM as LIT_SYSTEM, format_prompt as lit_format
from ara.prompts.codegen import SYSTEM as CODEGEN_SYSTEM, format_prompt as codegen_format
from ara.prompts.critic import SYSTEM as CRITIC_SYSTEM, format_prompt as critic_format
from ara.prompts.synthesizer import SYSTEM as SYNTH_SYSTEM, format_prompt as synth_format


class TestHypothesisPrompts:
    def test_system_has_key_sections(self):
        assert "HYPOTHESIS" in HYP_SYSTEM
        assert "MECHANISM" in HYP_SYSTEM
        assert "SIGNAL" in HYP_SYSTEM

    def test_format_no_context(self):
        prompt = hyp_format("momentum in crypto")
        assert "momentum in crypto" in prompt
        assert "hypotheses" in prompt.lower()

    def test_format_with_context(self):
        ctx = [{"agent": "lit", "role": "reviewer", "response": "prior work shows decay"}]
        prompt = hyp_format("test query", ctx)
        assert "prior work" in prompt


class TestLiteraturePrompts:
    def test_system_references_papers(self):
        assert "Fama-French" in LIT_SYSTEM
        assert "McLean & Pontiff" in LIT_SYSTEM

    def test_format(self):
        prompt = lit_format("momentum alpha", "H1: cross-sectional momentum")
        assert "momentum alpha" in prompt
        assert "H1" in prompt


class TestCodegenPrompts:
    def test_system_has_contract(self):
        assert "BaseFactor" in CODEGEN_SYSTEM
        assert "BaseSignal" in CODEGEN_SYSTEM
        assert "lookahead" in CODEGEN_SYSTEM.lower()
        assert "SignalOutput" in CODEGEN_SYSTEM

    def test_format_basic(self):
        prompt = codegen_format(
            hypothesis="momentum decays over 20 days",
            mechanism="mean reversion after overreaction",
        )
        assert "momentum decays" in prompt
        assert "mean reversion" in prompt

    def test_format_with_feedback(self):
        prompt = codegen_format(
            hypothesis="vol clustering",
            mechanism="GARCH-like",
            feedback_context="Sharpe was too low, increase lookback window",
        )
        assert "PREVIOUS ITERATION FEEDBACK" in prompt
        assert "Sharpe was too low" in prompt

    def test_format_with_literature(self):
        prompt = codegen_format(
            hypothesis="carry trade",
            mechanism="interest rate differential",
            literature_context="Brunnermeier 2009 shows crash risk in carry",
        )
        assert "LITERATURE CONTEXT" in prompt
        assert "Brunnermeier" in prompt


class TestCriticPrompts:
    def test_system_critique_dimensions(self):
        assert "DATA MINING" in CRITIC_SYSTEM
        assert "LOOKAHEAD" in CRITIC_SYSTEM
        assert "OVERFITTING" in CRITIC_SYSTEM
        assert "CREDIBILITY" in CRITIC_SYSTEM

    def test_system_has_convergence_guidance(self):
        assert "CONVERGENCE FEEDBACK" in CRITIC_SYSTEM
        assert "quantitative gates" in CRITIC_SYSTEM

    def test_format(self):
        prompt = critic_format("evaluate alpha", "sharpe = 2.0, t-stat = 3.5")
        assert "evaluate alpha" in prompt
        assert "sharpe" in prompt


class TestSynthesizerPrompts:
    def test_system_structure(self):
        assert "Executive Summary" in SYNTH_SYSTEM
        assert "Surviving Hypotheses" in SYNTH_SYSTEM
        assert "Implementation Roadmap" in SYNTH_SYSTEM

    def test_format(self):
        prompt = synth_format("summarize research", "H1 survived with score 8/10")
        assert "summarize research" in prompt
        assert "H1 survived" in prompt
