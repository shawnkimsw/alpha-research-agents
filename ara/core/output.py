from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ara.core.orchestrator import ResearchSession

logger = logging.getLogger(__name__)


class OutputManager:
    def __init__(self, output_dir: str = "outputs") -> None:
        self.output_dir = Path(output_dir)

    def save_session(self, session: ResearchSession, query: str) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        slug = self._slugify(session.config.name)
        session_dir = self.output_dir / f"{timestamp}_{slug}"
        session_dir.mkdir(parents=True, exist_ok=True)

        self._save_metadata(session_dir, session, query)
        self._save_findings(session_dir, session)
        self._save_report(session_dir, session)
        self._save_full_transcript(session_dir, session)

        logger.info(f"session saved to {session_dir}")
        return session_dir

    def _save_metadata(self, path: Path, session: ResearchSession, query: str) -> None:
        metadata = {
            "query": query,
            "config_name": session.config.name,
            "provider": session.config.provider,
            "n_agents": len(session.config.agents),
            "agents": [
                {"name": a.name, "role": a.role, "model": a.model}
                for a in session.config.agents
            ],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    def _save_findings(self, path: Path, session: ResearchSession) -> None:
        findings_dir = path / "findings"
        findings_dir.mkdir(exist_ok=True)

        for i, finding in enumerate(session.shared_context):
            agent = finding.get("agent", f"agent_{i}")
            stage = finding.get("stage", f"stage_{i}")
            filename = f"{i:02d}_{stage}_{agent}.md"
            content = f"# {agent} ({finding.get('role', '')})\n\n{finding.get('response', '')}"
            with open(findings_dir / filename, "w") as f:
                f.write(content)

    def _save_report(self, path: Path, session: ResearchSession) -> None:
        if session.final_report:
            with open(path / "report.md", "w") as f:
                f.write(session.final_report)

    def _save_full_transcript(self, path: Path, session: ResearchSession) -> None:
        transcript = []
        for name, state in session.agent_states.items():
            for msg in state.messages:
                transcript.append({
                    "agent": name,
                    "role": msg.role.value,
                    "content": msg.content[:5000],
                })

        with open(path / "transcript.jsonl", "w") as f:
            for entry in transcript:
                f.write(json.dumps(entry) + "\n")

    @staticmethod
    def _slugify(text: str) -> str:
        return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")[:50]
