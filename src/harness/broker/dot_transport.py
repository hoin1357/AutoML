"""DEV-only diagnostic mailbox for a real, app-authored Dot agent round trip.

The calling host, not this transport, invokes the selected Dot agent. A returned
raw answer is NOT a provider-authenticated receipt. No answer from this bridge
authorizes a broker action, model fit or official evaluation.
"""

import json
import math
import os
import re
import stat
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from .._artifact_io import ArtifactIntegrityError, json_bytes, read_artifact_bytes, require_plain, sha256, write_atomic_bytes
from .codex_transport import CODEX_EFFORTS, _prompt_message
from .context import RoleContext
from .transport import TransportResult, wire_schema_json


_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
# Initially only the pre-training app consultation role. No evaluation, model
# design, prediction, file-reading or post-fit contexts may cross this bridge.
_DEV_ROLES = frozenset({"consultation"})
_MAX_RESPONSE_BYTES = 2_000_000


def _strict_json(raw):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def nonfinite(_):
        raise ValueError("Non-finite JSON number")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def _schema_status(raw: str, schema: str) -> str:
    try:
        instance = _strict_json(raw)
    except (ValueError, RecursionError):
        return "invalid_json"
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return "schema_validation_unavailable"
    try:
        return "schema_valid" if Draft202012Validator(json.loads(schema)).is_valid(instance) else "schema_invalid"
    except (ValueError, TypeError, RecursionError):
        return "schema_validation_unavailable"


class DotAgentMailboxTransport:
    """An opt-in, one-shot diagnostics transport, not an official LLM provider.

    A fresh private response directory binds the exact app messages and schema
    to the selected model/effort and a request digest. A host may forward only
    `agent_message` to a fresh Dot agent. It atomically returns an envelope
    containing just request_id, request_sha256 and raw_response. The reply is
    inspected for JSON/schema conformance, NOT treated as metered or verified.
    """

    live = True

    def __init__(self, mailbox: Path, *, model: str, reasoning_effort: str,
                 dev_only: bool, timeout_seconds: float = 300):
        if dev_only is not True:
            raise ValueError("This mailbox is restricted to explicit DEV diagnostics.")
        if not isinstance(model, str) or model.lower().startswith("sk-") or not _MODEL_ID.fullmatch(model) or reasoning_effort not in CODEX_EFFORTS:
            raise ValueError("An explicit valid model and reasoning effort are required.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("A finite positive timeout is required.")
        self._mailbox = Path(mailbox)
        self._model, self._effort = model, reasoning_effort
        self._timeout = timeout_seconds
        self._used = False

    def run_spec(self) -> dict:
        return {"provider": "dot_agent_mailbox_dev", "model": self._model,
                "reasoning_effort": self._effort, "dev_only": True,
                "provider_verified": False, "usage_available": False,
                "timeout_seconds": self._timeout}

    def send(self, context: RoleContext) -> TransportResult:
        if self._used or context.role not in _DEV_ROLES:
            return TransportResult("unsupported")
        self._used = True
        try:
            self._mailbox.mkdir(mode=0o700, parents=True, exist_ok=True)
            parent = require_plain(self._mailbox)
            # No silent use of a shared/group/world-accessible POSIX mailbox.
            if not stat.S_ISDIR(parent.st_mode) or (os.name != "nt" and parent.st_mode & 0o077):
                return TransportResult("rejected")
            request_id = uuid4().hex
            folder = self._mailbox / request_id
            folder.mkdir(mode=0o700)
            prompt = "\n\n".join(_prompt_message(role, text, context.schema_name) for role, text in context.messages)
            schema = wire_schema_json(context, prompt)
            body = {"request_id": request_id, "role": context.role, "schema_name": context.schema_name,
                    "requested_model": self._model, "requested_effort": self._effort,
                    "messages": [list(item) for item in context.messages], "schema_json": schema,
                    "agent_message": prompt + "\n\n<output_schema>\n" + schema + "\n</output_schema>"}
            request_hash = sha256(json_bytes(body))
            write_atomic_bytes(folder / "request.json", json_bytes({**body, "request_sha256": request_hash}))
            timeout = min(self._timeout, context.timeout_seconds or self._timeout)
            deadline = monotonic() + timeout
            response_path = folder / "response.json"
            while monotonic() < deadline:
                try:
                    encoded = read_artifact_bytes(response_path, limit=_MAX_RESPONSE_BYTES)
                except FileNotFoundError:
                    sleep(min(0.1, max(0, deadline - monotonic())))
                    continue
                try:
                    reply = _strict_json(encoded)
                    valid_envelope = (isinstance(reply, dict)
                        and set(reply) == {"request_id", "request_sha256", "raw_response"}
                        and reply["request_id"] == request_id and reply["request_sha256"] == request_hash
                        and isinstance(reply["raw_response"], str) and bool(reply["raw_response"].strip()))
                except (ValueError, RecursionError):
                    valid_envelope = False
                if not valid_envelope:
                    self._record(folder, request_hash, "invalid_envelope")
                    return TransportResult("rejected")
                raw = reply["raw_response"]
                self._record(folder, request_hash, "raw_response_received", response_sha256=sha256(raw.encode("utf-8")),
                             schema_status=_schema_status(raw, schema))
                # No provider token counts or attestations are available. The
                # raw response remains in the dedicated DEV mailbox for audit;
                # it cannot be used as an accepted research/design response.
                return TransportResult("usage_unconfirmed")
            self._record(folder, request_hash, "timeout")
            return TransportResult("timeout")
        except (OSError, ArtifactIntegrityError, ValueError, TypeError, RecursionError):
            return TransportResult("rejected")

    @staticmethod
    def _record(folder, request_hash, relay_status, **observed):
        write_atomic_bytes(folder / "diagnostic.json", json_bytes({"request_sha256": request_hash,
            "relay_status": relay_status, "provider_verified": False,
            "provider_request_id": None, "actual_model": None, "input_tokens": None,
            "output_tokens": None, "research_action_authorized": False, **observed}))
