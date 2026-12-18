"""One-attempt transports. Only the broker may authorize another attempt."""

import json
import math
import re
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from time import monotonic
from typing import Literal, Protocol, get_args

from .context import RoleContext
from .injection_guard import InjectionBlocked, validate_output
from .release import canonical_json


TransportStatus = Literal[
    "completed", "refusal", "incomplete", "missing_output", "unsupported",
    "not_configured", "timeout", "rate_limited", "quota_exceeded", "unavailable", "rejected",
    "usage_unconfirmed",
]
TRANSPORT_STATUSES = frozenset(get_args(TransportStatus))
TRANSIENT_TRANSPORT_STATUSES = frozenset({"timeout", "rate_limited", "unavailable"})
TRANSPORT_RETRY_DELAYS = (15, 30, 60)
_OPENAI_QUOTA_CODES = (
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
)
_PROVIDER_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")


class TransportFailure(ValueError):
    def __init__(self, stage: str, status: TransportStatus):
        self.transport_status = status
        super().__init__(f"{stage} transport failed ({status}).")


@dataclass(frozen=True)
class TransportResult:
    status: TransportStatus
    output: str | None = None
    provider_request_id: str | None = None
    actual_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_output_tokens: int | None = None


class APITransport(Protocol):
    live: bool

    def run_spec(self) -> dict: ...

    def send(self, context: RoleContext) -> TransportResult: ...


def normalize_transport_result(result: TransportResult) -> TransportResult:
    """Keep only known statuses and require text for a completed attempt."""
    if not isinstance(result, TransportResult):
        return TransportResult("rejected")
    status = result.status
    if type(status) is not str or status not in TRANSPORT_STATUSES:
        return TransportResult("rejected")
    metadata = {}
    for field in ("provider_request_id", "actual_model"):
        value = getattr(result, field)
        if value is None:
            continue
        if type(value) is not str or not _PROVIDER_ID.fullmatch(value):
            metadata[field] = None
            continue
        try:
            validate_output({field: value}, "")
        except InjectionBlocked:
            metadata[field] = None
    for field in ("input_tokens", "output_tokens", "cached_input_tokens", "reasoning_output_tokens"):
        value = getattr(result, field)
        if value is not None and (type(value) is not int or not 0 <= value <= 2**31 - 1):
            metadata[field] = None
    if status == "completed" and (not isinstance(result.output, str) or not result.output.strip()):
        metadata.update(status="missing_output", output=None)
    return replace(result, **metadata) if metadata else result


_attempt_observer = ContextVar("attempt_observer", default=None)
_wire_sizes = ContextVar("wire_sizes", default=None)
_dot_search_session = ContextVar("dot_search_session", default=None)


@contextmanager
def _bounded_dot_search(session):
    """Private Studio worker scope, never inferred from a transport's wire fields."""
    from .dot_assisted_transport import DotAssistedTransport

    if (type(session.transport) is not DotAssistedTransport
            or session.meta.get("provider") != "dot_assisted"
            or session.meta.get("search_only") is not True
            or not session.live):
        raise ValueError("Invalid bounded Dot Search transport.")
    token = _dot_search_session.set(session)
    try:
        yield
    finally:
        _dot_search_session.reset(token)


def _is_bounded_dot_search(session):
    return session is not None and _dot_search_session.get() is session


def note_studio_codex(project_id: str, model: str, effort: str | None):
    """Bind the native CLI dispatch to this Studio project, outside LLM prompts."""
    sizes = _wire_sizes.get()
    if sizes is not None and re.fullmatch(r"[0-9a-f]{32}", project_id) and _PROVIDER_ID.fullmatch(model):
        sizes["dispatch"] = dict(project_id=project_id, provider="codex-cli",
                                 requested_model=model, requested_effort=effort)


def wire_schema_json(context: RoleContext, request: str | list) -> str:
    """Omit redundant schema labels on the wire only. Never traverse instance values."""
    def compact(node, label=None):
        if not isinstance(node, dict):
            return
        if label and node.get("title") in (label, label.replace("_", " ").title()):
            node.pop("title")
        for key in ("properties", "$defs"):
            for name, child in node.get(key, {}).items():
                compact(child, name)
        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            for child in node.get(key, ()):
                compact(child)
        for key in ("items", "additionalProperties"):
            compact(node.get(key))

    schema = json.loads(context.schema_json)
    compact(schema, context.schema_name)
    encoded = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    sizes = _wire_sizes.get()
    if sizes is not None:
        # CLI stdin or compact API input array, excluding SDK and provider framing.
        text = request if isinstance(request, str) else canonical_json(request)
        sizes.update(request_bytes=len(text.encode("utf-8")), schema_bytes=len(encoded.encode("utf-8")))
    return encoded


@contextmanager
def observe_attempts(record: Callable):
    """Observe sends only in this pipeline stage, including nested stages and retries."""
    token = _attempt_observer.set(record)
    try:
        yield
    finally:
        _attempt_observer.reset(token)


def send_attempt(transport: APITransport, context: RoleContext) -> TransportResult:
    """Make one attempt and normalize its status before handling or recording it."""
    record = _attempt_observer.get()
    sizes = {}
    token = _wire_sizes.set(sizes if record else None)
    started = monotonic()
    result = None
    try:
        try:
            response = transport.send(context)
        except RuntimeError as error:
            # Distinguish rejected admission from a host stop after a metered
            # response. The latter still owes the pipeline its exact receipt.
            if getattr(error, "host_stop", False) or getattr(error, "budget_status", None):
                result = getattr(error, "settled_result", None)
                if result is None:
                    record = None
            raise
        except TimeoutError:
            response = TransportResult("timeout")
        except OSError:
            response = TransportResult("unavailable")
        result = normalize_transport_result(response)
        if (context.role == "model_design" and transport.live and result.status == "completed"
                and None in (result.input_tokens, result.output_tokens)
                and not _is_bounded_dot_search(transport)):
            # A delivered answer is not authorization to execute. Withhold the
            # action, but preserve known usage and the provider receipt for the audit.
            result = replace(result, status="usage_unconfirmed", output=None)
        return result
    finally:
        _wire_sizes.reset(token)
        # A scripted interruption before an offline response made no provider call.
        if record and (result is not None or transport.live):
            record(context, result, monotonic() - started, sizes)


def transport_retry_delay(status: TransportStatus, failures: int) -> int | None:
    """Give the delay for a transient streak, or None when no retry remains."""
    if status not in TRANSIENT_TRANSPORT_STATUSES or not 1 <= failures <= len(TRANSPORT_RETRY_DELAYS):
        return None
    return 0 if status == "timeout" else TRANSPORT_RETRY_DELAYS[failures - 1]


class ScriptedTransport:
    live = False

    def __init__(self, responses: Iterable[dict | TransportResult]):
        self._responses = iter(
            response if isinstance(response, TransportResult)
            else TransportResult("completed", canonical_json(response))
            for response in responses
        )

    def send(self, context: RoleContext) -> TransportResult:
        return next(self._responses, TransportResult("missing_output"))

    def run_spec(self) -> dict:
        return {"provider": "scripted", "endpoint": None}


class OpenAIResponsesTransport:
    """Stateless, strict responses with an optional fake client factory for tests."""

    live = True
    endpoint = "https://api.openai.com/v1"

    def __init__(
        self, model: str, *, max_output_tokens: int | None, timeout_seconds: float = 90,
        api_key: str | None = None, client_factory: Callable | None = None,
        reasoning_effort: str | None = None,
    ):
        if (
            not isinstance(model, str) or not model.strip()
            or (max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens < 1))
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise ValueError("A model and positive request limits are required")
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._timeout_seconds = timeout_seconds
        self._api_key = api_key
        self._client_factory = client_factory
        self._reasoning_effort = reasoning_effort
        self._client = None

    def run_spec(self) -> dict:
        try:
            sdk_version = version("openai")
        except PackageNotFoundError:
            sdk_version = None
        return {
            "provider": "openai_responses",
            "endpoint": self.endpoint,
            "sdk_version": sdk_version,
            "model": self._model,
            "max_output_tokens": self._max_output_tokens,
            "timeout_seconds": self._timeout_seconds,
            "store": False,
            "sdk_max_retries": 0,
            **({"reasoning_effort": self._reasoning_effort} if self._reasoning_effort else {}),
        }

    def send(self, context: RoleContext) -> TransportResult:
        if self._client is None:
            try:
                if self._client_factory is None:
                    from openai import OpenAI
                    factory = OpenAI
                else:
                    factory = self._client_factory
                client_options = {
                    "base_url": self.endpoint,
                    "max_retries": 0,
                    "timeout": self._timeout_seconds,
                }
                if self._api_key is not None:
                    client_options["api_key"] = self._api_key
                self._client = factory(**client_options)
                create = self._client.responses.create
            except (ImportError, AttributeError, TypeError):
                self._client = None
                return TransportResult("unsupported")
            except Exception:
                self._client = None
                return TransportResult("not_configured")
        else:
            create = self._client.responses.create

        try:
            messages = [{"role": role, "content": content} for role, content in context.messages]
            effort = context.reasoning_effort(self._reasoning_effort)
            limits = (self._max_output_tokens, context.max_output_tokens)
            output_limit = min((value for value in limits if value is not None), default=None)
            response = create(
                model=self._model,
                input=messages,
                text={"format": {
                    "type": "json_schema",
                    "name": context.schema_name,
                    "strict": True,
                    "schema": json.loads(wire_schema_json(context, messages)),
                }},
                store=False,
                **({"max_output_tokens": output_limit} if output_limit is not None else {}),
                **({"timeout": min(self._timeout_seconds, context.timeout_seconds)} if context.timeout_seconds else {}),
                **({"reasoning": {"effort": effort}} if effort else {}),
            )
        except Exception as error:
            code = getattr(error, "status_code", None)
            if type(code) is not int:
                code = None
            request_id = getattr(error, "request_id", None)
            error_type = type(error).__name__
            if code == 429:
                # Retrying a billing denial cannot restore access. Only retain a safe status.
                if (getattr(error, "code", None) in _OPENAI_QUOTA_CODES
                        or getattr(error, "type", None) == "insufficient_quota"):
                    return TransportResult("quota_exceeded", provider_request_id=request_id)
                return TransportResult("rate_limited", provider_request_id=request_id)
            if error_type == "APITimeoutError" or isinstance(error, TimeoutError) or code == 408:
                return TransportResult("timeout", provider_request_id=request_id)
            if error_type == "APIConnectionError" or (code is not None and code >= 500):
                return TransportResult("unavailable", provider_request_id=request_id)
            if code in {400, 404, 422} or isinstance(error, TypeError):
                return TransportResult("unsupported", provider_request_id=request_id)
            if code in {401, 403}:
                return TransportResult("not_configured", provider_request_id=request_id)
            return TransportResult("rejected", provider_request_id=request_id)

        usage = getattr(response, "usage", None)
        metadata = {
            "provider_request_id": getattr(response, "_request_id", None),
            "actual_model": getattr(response, "model", None),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cached_input_tokens": getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None),
            "reasoning_output_tokens": getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None),
        }
        status = getattr(response, "status", None)
        if status == "incomplete":
            return TransportResult("incomplete", **metadata)
        if status != "completed":
            return TransportResult("rejected", **metadata)
        output = getattr(response, "output", None)
        if not isinstance(output, (list, tuple)):
            return TransportResult("missing_output", **metadata)
        output_parts = []
        for item in output:
            item_type = getattr(item, "type", None)
            if item_type == "reasoning":
                continue
            if item_type != "message":
                return TransportResult("missing_output", **metadata)
            if getattr(item, "status", None) != "completed":
                return TransportResult("incomplete", **metadata)
            content = getattr(item, "content", None)
            if not isinstance(content, (list, tuple)):
                return TransportResult("missing_output", **metadata)
            for part in content:
                part_type = getattr(part, "type", None)
                if part_type == "refusal":
                    return TransportResult("refusal", **metadata)
                if part_type != "output_text":
                    return TransportResult("missing_output", **metadata)
                output_parts.append(getattr(part, "text", None))
        if len(output_parts) != 1 or not isinstance(output_parts[0], str) or not output_parts[0].strip():
            return TransportResult("missing_output", **metadata)
        return TransportResult("completed", output_parts[0], **metadata)
