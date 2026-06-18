from ara.workflows.alpha_discovery import AlphaDiscoveryWorkflow


class TestAlphaDiscoveryWorkflow:
    def test_stages(self):
        wf = AlphaDiscoveryWorkflow()
        assert len(wf.stages) == 5
        assert wf.stages[0] == "hypothesis_generation"
        assert wf.stages[-1] == "synthesis"

    def test_default_config(self):
        wf = AlphaDiscoveryWorkflow()
        assert wf.config.name == "alpha_discovery"
        assert len(wf.config.agents) == 5

    def test_agent_roles(self):
        wf = AlphaDiscoveryWorkflow()
        roles = {a.role for a in wf.config.agents}
        assert "hypothesis_generator" in roles
        assert "critic" in roles
        assert "synthesizer" in roles
