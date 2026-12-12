"""One fresh Codex CLI request implementing the broker's stateless transport."""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .context import RoleContext
from .transport import TransportResult, TransportStatus


def _failure_status(error: str) -> TransportStatus:
    error = error.casefold()
    if re.search(r"\b(?:429|rate[ _-]limit(?:ed|[ _-]exceeded)?|usage[ _-]limit(?:[ _-]reached)?|"
                 r"too many requests)\b", error):
        return "rate_limited"
    if re.search(r"\b(?:401|403|not logged in|unauthorized|authentication required)\b", error):
        return "not_configured"
    if re.search(r"\b(?:408|timed?[ _-]out|timeout)\b", error):
        return "timeout"
    if re.search(
        r"\b(?:50[0234]|service[ _-]unavailable|server[ _-]error|overloaded|"
        r"connection (?:failed|refused|reset)|failed to connect|stream disconnected)\b", error,
    ):
        return "unavailable"
    if re.search(r"\b(?:unknown (?:option|argument)|unsupported(?:_model| model| option))\b", error):
        return "unsupported"
    return "rejected"


class CodexEphemeralTransport:
    """Use the CLI's existing login and pass only the role messages over stdin."""

    live = True

    def __init__(
        self, model: str, *, executable: str | Path = "codex",
        reasoning_effort: str = "medium", timeout_seconds: float = 300,
    ):
        if not model.strip() or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("A model and positive request timeout are required.")
        if reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError("Unknown Codex reasoning effort.")
        resolved = shutil.which(str(executable))
        if resolved is None:
            raise ValueError("Codex executable was not found.")
        self._executable = str(Path(resolved).resolve())
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._timeout_seconds = timeout_seconds

    def run_spec(self) -> dict:
        return {
            "provider": "codex_ephemeral", "endpoint": None, "model": self._model,
            "reasoning_effort": self._reasoning_effort, "sandbox": "read-only",
            "ephemeral": True, "timeout_seconds": self._timeout_seconds,
        }

    def send(self, context: RoleContext) -> TransportResult:
        with TemporaryDirectory(prefix="harness-role-") as session:
            root = Path(session)
            workspace = root / "workspace"
            workspace.mkdir()
            schema = root / "schema.json"
            schema.write_text(context.schema_json, encoding="utf-8")
            final_message = root / "reply.json"
            command = [
                self._executable, "exec", "--ephemeral", "--skip-git-repo-check",
                "--ignore-user-config", "--ignore-rules", "-s", "read-only",
                "-C", str(workspace), "-m", self._model,
                "-c", f'model_reasoning_effort="{self._reasoning_effort}"',
                "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
                "-c", "project_doc_max_bytes=0",
                "--disable", "shell_tool", "--disable", "unified_exec",
                "--disable", "hooks", "--disable", "plugins", "--disable", "apps",
                "--disable", "computer_use", "--disable", "in_app_browser",
                "--disable", "memories", "--disable", "multi_agent", "--disable", "multi_agent_v2",
                "--enable", "skip_host_skill_discovery", "--enable", "omit_skill_descriptions",
                "--output-schema", str(schema), "--output-last-message", str(final_message),
                "--json", "-",
            ]
            prompt = "\n\n".join(
                f"<{role}>\n{content}\n</{role}>" if role == "system" else
                json.dumps({"role": role, "content": content}, ensure_ascii=False)
                for role, content in context.messages
            )
            try:
                process = subprocess.run(
                    command, input=prompt, capture_output=True, encoding="utf-8",
                    errors="replace", timeout=self._timeout_seconds, check=False,
                    cwd=workspace,
                )
            except subprocess.TimeoutExpired:
                return TransportResult("timeout")
            except OSError:
                return TransportResult("unavailable")
            return self._result(process, final_message)

    def _result(self, process: subprocess.CompletedProcess, final_message: Path) -> TransportResult:
        request_id, usage = None, None
        failed = False
        errors = []
        for line in process.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "thread.started":
                request_id = event.get("thread_id")
            if event.get("type") == "turn.completed":
                usage = event.get("usage")
                if not isinstance(usage, dict):
                    usage = {}
            if event.get("type") in ("error", "turn.failed"):
                errors.append(json.dumps(event))
                failed |= event["type"] == "turn.failed"
        if process.returncode or failed:
            status = _failure_status("\n".join([*errors, process.stderr]))
            return TransportResult(status, provider_request_id=request_id)
        if usage is None:
            return TransportResult("incomplete", provider_request_id=request_id)
        try:
            output = final_message.read_text(encoding="utf-8").strip()
        except (FileNotFoundError, UnicodeError):
            output = ""
        except OSError:
            return TransportResult("unavailable", provider_request_id=request_id)
        return TransportResult(
            "completed" if output else "missing_output", output or None,
            provider_request_id=request_id, input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )


CodexCLITransport = CodexEphemeralTransport
