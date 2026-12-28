"""Two distinct, app-authored planning exchanges for a synthetic .invalid fixture.

No operational provider, inbox, network or body adapter. Only a trusted in-process fixture
driver receives request bytes. Its reply must echo this exchange's fresh ID and digest; it
supplies no diagnostics, bindings, scope, clocks or authority. Synthetic wires are not
provider-authenticated. Planning results alone cannot open any source or final evaluation.
"""
from __future__ import annotations

from os import getpid
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4
from weakref import ReferenceType, ref

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_bundle_bridge import (
    BundlePlanningScope, RelayWire, bind_bundle_outer_plan, prepare_bundle_outer_request,
    verify_bundle_outer_binding,
)
from harness.model_lab.declarative_bundle_plan import (
    BundlePublisherDescriptor, _descriptor, build_bundle_admission_role_context,
    build_bundle_relay_diagnostic, build_bundle_relay_request,
)
from harness.model_lab.declarative_combined_plan import build_combined_admission_role_context
from harness.source_intake_reservation import ApprovedSource
from .codex_transport import _prompt_message
from .dot_combined_planning_transport import MIN_POST_PLANNING_CALLS
from .dot_transport import _schema_status
from .transport import wire_schema_json


class BundleFixturePlanningError(ValueError):
    """App-generated fixed reason only. No role answer, exception detail or source locator."""
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _need(ok, code):
    if not ok:
        raise BundleFixturePlanningError(code)


def _outer_request(ctx, pin, model, effort):
    # Identical to the ordinary combined-role wire, *not* an ordinary assessment authority.
    _need((ctx.role, ctx.schema_name) == ("split_designer", "CombinedSourceAdmissionProposal"),
          "bundle_fixture_wrong_role")
    prompt = "\n\n".join(_prompt_message(role, text, ctx.schema_name) for role, text in ctx.messages)
    schema = wire_schema_json(ctx, prompt)
    body = dict(request_id=uuid4().hex, role=ctx.role, schema_name=ctx.schema_name,
        requested_model=model, requested_effort=effort, messages=[list(m) for m in ctx.messages],
        schema_json=schema, agent_message=prompt+"\n\n<output_schema>\n"+schema+"\n</output_schema>",
        relay_scope="combined_source_planning_only", combined_planning_authority_sha256=pin)
    return {**body, "request_sha256": sha256(json_bytes(body))}


def _outer_diagnostic(request, raw):
    status = _schema_status(raw, request["schema_json"])
    return dict(request_sha256=request["request_sha256"], response_sha256=sha256(raw.encode()),
        relay_status="raw_response_received", relay_scope="combined_source_planning_only",
        combined_planning_authority_sha256=request["combined_planning_authority_sha256"],
        schema_status=status, research_response_eligible=status == "schema_valid",
        provider_verified=False, provider_request_id=None, actual_model=None,
        input_tokens=None, output_tokens=None, cost=None, official_action_authorized=False,
        source_access_authorized=False, provider_authenticated_authority=False, research_action_authorized=False)


class BundleFixturePlanningSession:
    """One original live call/time budget; no role-plan restoration or retries.

    The trusted host separately pins this very session BEFORE dispatch. The owner
    identity and PID prevent another object/process from reusing the same live ledger.
    The result and
    remaining-budget properties are diagnostics, not host-authenticated source grants.
    """
    provider_verified = False
    source_access_authorized = False
    official_evaluation_authorized = False

    def __init__(self, *, scope, expected_planning_sha256, source, descriptor, accepted_goal,
                 research_mode, cancelled=None):
        _need(type(self) is BundleFixturePlanningSession and not hasattr(self, "_owner_ref"),
              "bundle_fixture_session_owner")
        start = monotonic()
        from harness.studio import assessment_scope_sha256
        _need(type(scope) is BundlePlanningScope and type(source) is ApprovedSource
              and type(descriptor) is BundlePublisherDescriptor
              and (cancelled is None or callable(cancelled)), "bundle_fixture_settings")
        _need(all(v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases))
              and (urlsplit(source.locator).hostname or "").endswith(".invalid"), "bundle_fixture_synthetic_only")
        # Snapshot the reviewed facts, not mutable caller-owned nested Pydantic lists.
        reviewed = _descriptor(descriptor)
        _need(type(expected_planning_sha256) is str and scope.planning_sha256 == expected_planning_sha256
              and reviewed.descriptor_sha256 == source.descriptor_sha256 == scope.descriptor_sha256
              and source.binding_sha256 == scope.source_binding_sha256
              and type(accepted_goal) is str and accepted_goal == accepted_goal.strip()
              and scope.accepted_goal_sha256 == canonical_sha256(accepted_goal)
              and scope.approved_scope_sha256 == assessment_scope_sha256(accepted_goal, research_mode),
              "bundle_fixture_scope")
        self._join_context = build_bundle_admission_role_context(descriptor=reviewed, accepted_goal=accepted_goal)
        self._args = dict(scope=scope, expected_planning_sha256=expected_planning_sha256, source=source,
                          descriptor=reviewed, accepted_goal=accepted_goal, research_mode=research_mode)
        self._cancelled = cancelled
        self._stopped = Event()
        self._lock = Lock()
        self._started = False
        self._host_bound = False
        self._planning_calls = 0
        self._worker_charged = False
        self._binding = None
        self._deadline = start + scope.max_seconds
        self._owner_pid = getpid()
        self._owner_ref = ref(self)

    def _require_owner(self):
        # Check before touching any inherited or shared lock. A copied object cannot
        # own this ledger, and a forked child must not wait on its parent's lock.
        owner = getattr(self, "_owner_ref", None)
        _need(type(self) is BundleFixturePlanningSession and type(owner) is ReferenceType
              and owner() is self and getattr(self, "_owner_pid", None) == getpid(),
              "bundle_fixture_session_owner")

    def __copy__(self):
        raise BundleFixturePlanningError("bundle_fixture_session_owner")

    def __deepcopy__(self, memo):
        raise BundleFixturePlanningError("bundle_fixture_session_owner")

    def __reduce__(self):
        raise BundleFixturePlanningError("bundle_fixture_session_owner")

    def __reduce_ex__(self, protocol):
        raise BundleFixturePlanningError("bundle_fixture_session_owner")

    def __setstate__(self, state):
        raise BundleFixturePlanningError("bundle_fixture_session_owner")

    def bind_fixture_host_once(self):
        """Pin this previously unstarted session to one host; no action grant or call debit."""
        self.check_live()
        with self._lock:
            _need(not self._started and not self._host_bound, "bundle_fixture_host_spent")
            self._host_bound = True

    @property
    def scope(self):
        self._require_owner()
        return self._args["scope"]

    @property
    def source(self):
        self._require_owner()
        return self._args["source"]

    @property
    def started(self):
        self._require_owner()
        with self._lock:
            return self._started

    @property
    def planning_calls_consumed(self):
        self._require_owner()
        with self._lock:
            return self._planning_calls

    @property
    def calls_consumed(self):
        self._require_owner()
        with self._lock:
            return self._planning_calls + int(self._worker_charged)

    @property
    def deadline_monotonic(self):
        self._require_owner()
        return self._deadline

    @property
    def remaining_seconds(self):
        self._require_owner()
        return max(0., self._deadline - monotonic())

    @property
    def remaining_calls(self):
        self._require_owner()
        return self.scope.max_calls - self.calls_consumed

    def _is_cancelled(self):
        self._require_owner()
        if not self._stopped.is_set() and self._cancelled is not None:
            try:
                stop = self._cancelled()
            except Exception:  # callback failure cannot make a cancelled fixture live
                stop = True
            if stop is not False:
                self._stopped.set()
        return self._stopped.is_set()

    def check_live(self):
        self._require_owner()
        _need(not self._is_cancelled(), "bundle_fixture_cancelled")
        _need(self.remaining_seconds > 0, "bundle_fixture_deadline")

    def _exchange(self, exchange, request, *, join):
        self.check_live()
        outgoing = json_bytes(request)
        _need(0 < len(outgoing) <= 2_000_000, "bundle_fixture_request_bounds")
        limit = self.scope.max_response_bytes
        done, replies = Event(), []
        with self._lock:
            _need(self._planning_calls == (0 if join else 1)
                  and self.scope.max_calls - self._planning_calls > MIN_POST_PLANNING_CALLS,
                  "bundle_fixture_call_budget")
            self._planning_calls += 1  # spent BEFORE handing bytes to fixture; never refund

        def invoke():
            try:
                # Driver may forward only agent_message to a synthetic role double. A
                # trustworthy driver is NOT a provider receipt. No mailbox/body handles.
                self.check_live()
                response = exchange(outgoing, timeout=self.remaining_seconds, max_response_bytes=limit,
                                    cancelled=self._is_cancelled)
                if type(response) is bytes and 0 < len(response) <= 6*limit+4096:
                    replies.append(response)
            except Exception:
                pass  # no driver-supplied text crosses the boundary
            finally:
                done.set()

        # A non-cooperative test double cannot delay the host past its deadline, resurrect a
        # timed-out/cancelled call, or dispatch the outer role later. Never join a late driver.
        Thread(target=invoke, daemon=True, name="synthetic-bundle-planner").start()
        while not done.wait(min(0.05, self.remaining_seconds)):
            self.check_live()
        self.check_live()
        _need(len(replies) == 1, "bundle_fixture_transport_failed")
        encoded = replies[0]
        try:
            reply = _llm_json.loads(encoded)
            valid = (type(reply) is dict and set(reply) == {"request_id", "request_sha256", "raw_response"}
                     and reply["request_id"] == request["request_id"]
                     and reply["request_sha256"] == request["request_sha256"]
                     and type(reply["raw_response"]) is str and bool(reply["raw_response"].strip())
                     and 0 < len(reply["raw_response"].encode("utf-8")) <= limit)
        except (ValueError, TypeError, UnicodeError, RecursionError):
            valid = False
        _need(valid, "bundle_fixture_invalid_response")
        raw = reply["raw_response"]
        diagnostic = (build_bundle_relay_diagnostic if join else _outer_diagnostic)(request, raw)
        return RelayWire(outgoing, encoded, json_bytes(diagnostic))

    def run(self, exchange):
        """Publish once to a host-injected fixture driver, not a caller-supplied role wire."""
        self._require_owner()
        with self._lock:
            _need(not self._started, "bundle_fixture_session_spent")
            self._started = True
        _need(callable(exchange), "bundle_fixture_transport_failed")
        try:
            self.check_live()
            scope = self.scope
            first = build_bundle_relay_request(self._join_context, request_id=uuid4().hex,
                planning_authority_sha256=scope.planning_sha256, model=scope.model, effort=scope.effort)
            join_wire = self._exchange(exchange, first, join=True)
            parent = prepare_bundle_outer_request(**self._args, join_wire=join_wire)
            ctx = build_combined_admission_role_context(descriptor=parent.derived_descriptor,
                                                       accepted_goal=self._args["accepted_goal"])
            second = _outer_request(ctx, parent.planning_sha256, scope.model, scope.effort)
            _need(first["request_id"] != second["request_id"], "bundle_fixture_duplicate_request")
            outer_wire = self._exchange(exchange, second, join=False)
            result = bind_bundle_outer_plan(**self._args, join_wire=join_wire, outer_wire=outer_wire)
            self.check_live()
            with self._lock:
                self._binding = result
            return result
        except BundleFixturePlanningError:
            raise
        except (TypeError, ValueError, KeyError, RecursionError, UnicodeError, OverflowError) as exc:
            # Only expose the explicit defer distinction; never echo role-supplied reason.
            code = ("bundle_fixture_deferred" if str(exc) in {"bundle_bridge_join_not_proposed",
                    "bundle_bridge_outer_not_proposed"} else "bundle_fixture_plan_rejected")
        raise BundleFixturePlanningError(code)

    def require_verified_binding(self, expected_binding_sha256):
        self.check_live()
        with self._lock:
            result = self._binding
        _need(result is not None and type(expected_binding_sha256) is str
              and result.binding_sha256 == expected_binding_sha256, "bundle_fixture_binding_mismatch")
        checked = verify_bundle_outer_binding(result, expected_binding_sha256=expected_binding_sha256,
                                              source=self.source)
        self.check_live()
        return checked

    def charge_worker_call(self, expected_binding_sha256):
        """Charge the single permitted fixture worker design call. No context dispatch here."""
        self.require_verified_binding(expected_binding_sha256)
        self.check_live()
        with self._lock:
            _need(self._planning_calls == 2 and not self._worker_charged
                  and self.scope.max_calls > self._planning_calls, "bundle_fixture_worker_call_spent")
            self._worker_charged = True
        self.check_live()
        return self.remaining_seconds
