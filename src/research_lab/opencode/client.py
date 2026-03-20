from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from research_lab.config import LabConfig
from research_lab.opencode.prompts import architecture_prompt, reflection_prompt
from research_lab.types import ArchitectureBlock, ArchitectureSpec, IdeaRecord, ReflectionNote, RunResult

logger = logging.getLogger(__name__)


@dataclass
class OpenCodeRunResponse:
    text: str
    raw_stdout: str


class OpenCodeResearcher:
    def __init__(self, config: LabConfig) -> None:
        self.config = config
        self._server_process: subprocess.Popen | None = None

    def _start_server(self) -> None:
        parsed = urlparse(self.config.opencode_url)
        port = parsed.port or 4096
        cmd = ["opencode", "serve", "--port", str(port)]
        self._server_process = subprocess.Popen(  # noqa: S603
            cmd,
            cwd=self.config.workspace_dir,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        time.sleep(1.2)

    def _run(self, message: str) -> OpenCodeRunResponse:
        cmd = [
            "opencode",
            "run",
            message,
            "--agent",
            self.config.opencode_agent,
            "--model",
            self.config.opencode_model_primary,
            "--format",
            "json",
            "--attach",
            self.config.opencode_url,
        ]
        completed = subprocess.run(
            cmd,
            cwd=self.config.workspace_dir,
            text=True,
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0 and any(
            token in (completed.stderr or "").lower()
            for token in ("connect", "attach", "refused", "econn")
        ):
            self._start_server()
            completed = subprocess.run(
                cmd,
                cwd=self.config.workspace_dir,
                text=True,
                capture_output=True,
                check=False,
            )

        if completed.returncode != 0:
            logger.warning("OpenCode primary model failed, trying fallback model.")
            fallback_cmd = cmd.copy()
            primary_idx = fallback_cmd.index(self.config.opencode_model_primary)
            fallback_cmd[primary_idx] = self.config.opencode_model_fallback
            completed = subprocess.run(
                fallback_cmd,
                cwd=self.config.workspace_dir,
                text=True,
                capture_output=True,
                check=False,
            )
        stdout = completed.stdout.strip()
        text = self._extract_text(stdout)
        return OpenCodeRunResponse(text=text, raw_stdout=stdout)

    @staticmethod
    def _extract_text(stdout: str) -> str:
        if not stdout:
            return ""
        text_parts: list[str] = []
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            for key in ("text", "content", "message"):
                value = event.get(key)
                if isinstance(value, str):
                    text_parts.append(value)
            if isinstance(event.get("delta"), str):
                text_parts.append(event["delta"])
        if text_parts:
            return "\n".join(text_parts).strip()
        return stdout

    @staticmethod
    def _extract_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("{") and text.endswith("}"):
            return json.loads(text)
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError("No JSON object found in response.")

    def propose_architecture(self, idea: IdeaRecord, max_param_budget: int) -> ArchitectureSpec:
        prompt = architecture_prompt(idea=idea, max_param_budget=max_param_budget)
        response = self._run(prompt)
        try:
            payload = self._extract_json(response.text)
            if "id" not in payload:
                payload["id"] = f"arch_{uuid4().hex[:10]}"
            return ArchitectureSpec.model_validate(payload)
        except Exception as exc:
            logger.warning("Falling back to default architecture spec due to parse error: %s", exc)
            return ArchitectureSpec(
                id=f"arch_{uuid4().hex[:10]}",
                name=f"Fallback architecture for {idea.id}",
                paradigm="dense",
                blocks=[ArchitectureBlock(kind="transformer", width=1024, depth=16, heads=16, extra={})],
                training_plan={"optimizer": "adamw", "scheduler": "cosine", "notes": "fallback generated spec"},
                expected_risks=["Needs manual review due to non-JSON OpenCode output."],
            )

    def reflect(self, idea: IdeaRecord, result: RunResult, spawned_ideas: list[IdeaRecord]) -> ReflectionNote:
        prompt = reflection_prompt(idea=idea, result=result)
        response = self._run(prompt)
        lines = [line.strip() for line in response.text.splitlines() if line.strip()]
        conclusion = lines[0] if lines else "No conclusion returned."
        patterns = lines[1:4] if len(lines) > 1 else ["Collect more observations before transfer."]
        return ReflectionNote(
            experiment_id=result.experiment_id,
            conclusions=conclusion[:4000],
            transferable_patterns=[line[:400] for line in patterns],
            spawned_ideas=spawned_ideas,
        )
