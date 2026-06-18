import json
import tempfile
from pathlib import Path

import pytest

from ara.core.config import AgentConfig, ResearchConfig
from ara.core.orchestrator import AgentState, ResearchSession
from ara.core.message import Message, Role
from ara.core.output import OutputManager


def _make_session() -> ResearchSession:
    config = ResearchConfig(
        name="test_session",
        agents=[AgentConfig(name="hyp", role="hypothesis_generator")],
    )
    session = ResearchSession(config=config)
    session.shared_context = [
        {"agent": "hyp", "role": "hypothesis_generator", "stage": "generation", "response": "H1: momentum works"},
        {"agent": "critic", "role": "critic", "stage": "critique", "response": "CREDIBILITY: 7/10"},
    ]
    session.final_report = "# Final Report\nMomentum hypothesis survived critique."

    state = AgentState(name="hyp")
    state.messages = [
        Message(role=Role.SYSTEM, content="You are a researcher."),
        Message(role=Role.USER, content="Generate hypotheses."),
    ]
    session.agent_states["hyp"] = state
    return session


class TestOutputManager:
    def test_save_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OutputManager(tmpdir)
            session = _make_session()
            out_dir = mgr.save_session(session, "test momentum alpha")

            assert out_dir.exists()
            assert (out_dir / "metadata.json").exists()
            assert (out_dir / "report.md").exists()
            assert (out_dir / "transcript.jsonl").exists()
            assert (out_dir / "findings").is_dir()

    def test_metadata_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OutputManager(tmpdir)
            session = _make_session()
            out_dir = mgr.save_session(session, "test query")

            with open(out_dir / "metadata.json") as f:
                meta = json.load(f)

            assert meta["query"] == "test query"
            assert meta["config_name"] == "test_session"
            assert meta["n_agents"] == 1
            assert "timestamp" in meta

    def test_findings_saved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OutputManager(tmpdir)
            session = _make_session()
            out_dir = mgr.save_session(session, "test")

            findings = list((out_dir / "findings").glob("*.md"))
            assert len(findings) == 2

    def test_report_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OutputManager(tmpdir)
            session = _make_session()
            out_dir = mgr.save_session(session, "test")

            report = (out_dir / "report.md").read_text()
            assert "Momentum hypothesis" in report

    def test_transcript_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = OutputManager(tmpdir)
            session = _make_session()
            out_dir = mgr.save_session(session, "test")

            lines = (out_dir / "transcript.jsonl").read_text().strip().split("\n")
            assert len(lines) == 2
            entry = json.loads(lines[0])
            assert entry["agent"] == "hyp"
            assert entry["role"] == "system"

    def test_slugify(self):
        assert OutputManager._slugify("Alpha Discovery") == "alpha_discovery"
        assert OutputManager._slugify("test-123!@#") == "test_123"
