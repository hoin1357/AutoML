"""One-attempt transports. Only the broker may authorize another attempt."""

import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Literal, Protocol

from .context import RoleContext
from .release import canonical_json


TransportStatus = Literal[
    "completed", "refusal", "incomplete", "missing_output", "unsupported",
    "not_configured", "timeout", "rate_limited", "unavailable", "rejected",
]


@dataclass(frozen=True)
class TransportResult:
    status: TransportStatus
    output: str | None = None
    provider_request_id: str | None = None
    actual_model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class APITransport(Protocol):
    live: bool

    def run_spec(self) -> dict: ...

    def send(self, context: RoleContext) -> TransportResult: ...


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
        self, model: str, *, max_output_tokens: int, timeout_seconds: float = 90,
        api_key: str | None = None, client_factory: Callable | None = None,
        reasoning_effort: str | None = None,
    ):
        if (
            not isinstance(model, str) or not model.strip() or type(max_output_tokens) is not int
            or max_output_tokens < 1 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0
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
            response = create(
                model=self._model,
                input=[{"role": role, "content": content} for role, content in context.messages],
                text={"format": {
                    "type": "json_schema",
                    "name": context.schema_name,
                    "strict": True,
                    "schema": json.loads(context.schema_json),
                }},
                store=False,
                max_output_tokens=self._max_output_tokens,
                **({"reasoning": {"effort": self._reasoning_effort}} if self._reasoning_effort else {}),
            )
        except Exception as error:
            code = getattr(error, "status_code", None)
            request_id = getattr(error, "request_id", None)
            error_type = type(error).__name__
            if code == 429:
                return TransportResult("rate_limited", provider_request_id=request_id)
            if error_type == "APITimeoutError" or isinstance(error, TimeoutError) or code == 408:
                return TransportResult("timeout", provider_request_id=request_id)
            if error_type == "APIConnectionError" or (isinstance(code, int) and code >= 500):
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
        }
        status = getattr(response, "status", None)
        if status == "incomplete":
            return TransportResult("incomplete", **metadata)
        if status != "completed":
            return TransportResult("rejected", **metadata)
        output_parts = []
        for item in getattr(response, "output", ()):
            if item.type == "reasoning":
                continue
            if item.type != "message":
                return TransportResult("missing_output", **metadata)
            if item.status != "completed":
                return TransportResult("incomplete", **metadata)
            for part in item.content:
                if part.type == "refusal":
                    return TransportResult("refusal", **metadata)
                if part.type != "output_text":
                    return TransportResult("missing_output", **metadata)
                output_parts.append(part.text)
        if len(output_parts) != 1 or not output_parts[0]:
            return TransportResult("missing_output", **metadata)
        return TransportResult("completed", output_parts[0], **metadata)
