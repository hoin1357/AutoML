"""Bind a metadata-only design to the consultation receipt and separately registered sources."""

import json
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, replace
from threading import Lock
from typing import Literal

from pydantic import Field

from harness.contracts.common import Contract, ID, SHA256, Text, canonical_json, canonical_sha256
from harness.contracts.consultation import ConsultationHandoff, DecisionTerms, Transcript, _scope_keys, matches_consultation_offer
from harness.service_ontology.catalog import ColumnRef


_REQUIREMENTS = "consultation-design-requirements.v1"
_MODEL_TRACKS = {"predictive_modeling", "reframed_prediction"}
_STOP_TRACKS = {"rule_first", "blocked_needs_data"}
_CHOICES = ("decision_time", "comparison", "original_option", "keep_original",
            "capacity", "miss_cost", "false_alarm_cost")

# Broker transport retains a JSON copy. Re-open the original evidence bundle after
# process restart instead of accepting a new hash supplied by a design author.
_issued = OrderedDict()
_issued_lock = Lock()


def _register_requirements(requirements):
    fingerprint = canonical_sha256(requirements)
    with _issued_lock:
        _issued[fingerprint] = None
        _issued.move_to_end(fingerprint)
        if len(_issued) > 4096:
            _issued.popitem(last=False)
    return requirements


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _data(value):
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def _refs(values):
    return {(item["table_id"], item["column"]) for item in map(_data, values)}


def _pairs(values):
    return [{"table_id": t, "column": c} for t, c in sorted(values)]


def _aliases(refs):
    return {f"{t}.{c}" for t, c in refs} | {c for _, c in refs}


def _checked_envelope(call, actor):
    envelope = call.get("envelope") if isinstance(call, dict) else None
    _require(isinstance(envelope, dict) and envelope.get("actor") == actor
             and call.get("envelope_sha256") == canonical_sha256(envelope),
             "Consultation receipt does not match the broker envelope.")
    if "receipt_sha256" in call:
        _require(call["receipt_sha256"] == canonical_sha256({k: v for k, v in call.items() if k != "receipt_sha256"}),
                 "The recorded consultation receipt changed.")
    return envelope


def _recorded_exclusion_revision(calls, previous_index, current_index, turns, indices, *, interactive=False):
    """Replay the broker's restoration checks against the verified customer turn."""
    from harness.broker import consultation_intent
    from harness.broker.dto import ConsultationPayload
    from harness.broker.service import (
        _ScopeAdjustment, _recorded_revision, _removed_scope_values, _valid_exclusion_revision,
    )

    previous_call, current_call = calls[previous_index], calls[current_index]
    semantic = interactive and current_call["envelope"].get("consultation_policy") == consultation_intent.POLICY
    previous, current = (call["envelope"]["payload"] for call in (previous_call, current_call))
    previous_id, current_id = (call.get("consultation_turn_id") for call in (previous_call, current_call))
    if (current.get("adjustment_reason") != "customer_revision"
            or not isinstance(previous_id, str) or not isinstance(current_id, str)):
        return False
    start, end = indices.get(previous_id), indices.get(current_id)
    if start is None or end is None or start % 2 != 1 or end % 2 != 1 or start + 2 > end:
        return False
    try:
        earlier, revised = (ConsultationPayload.model_validate(payload) for payload in (previous, current))
    except ValueError:
        return False
    if (earlier.decision_terms is None or revised.decision_terms is None or earlier.recommended_track is None
            or revised.recommended_track is None or not earlier.proposed_direction or not revised.proposed_direction
            or _scope_keys((earlier.proposed_direction,)) == _scope_keys((revised.proposed_direction,))
            or _scope_keys((earlier.decision_terms.original_option,)) != _scope_keys((revised.decision_terms.original_option,))):
        return False

    prefix = turns[:end]
    for i, turn in enumerate(turns[:end + 1]):
        response = turn.get("scope_response")
        if (turn.get("role") != ("consultation" if i % 2 else "customer") or not isinstance(turn.get("text"), str)
                or response is not None and (i % 2 or not isinstance(response, dict)
                    or not isinstance(response.get("proposal_turn_id"), str)
                    or response.get("choice") not in ("accept", "keep_original", "revise", "decline"))):
            return False
    # A clarification can answer an earlier request for changes. Require the
    # linked choice and replay the intervening displayed questions below.
    choice = {"proposal_turn_id": previous_id, "choice": "revise"}
    if (choice not in (prefix[start + 1].get("scope_response"), prefix[-1].get("scope_response"))
            or prefix[-1]["turn_id"] not in revised.source_turn_ids):
        return False

    positions = range(start, end + 1, 2)
    offer_chain = calls[previous_index:current_index + 1]
    if len(positions) != len(offer_chain):
        return False
    for position, call in zip(positions, offer_chain, strict=True):
        envelope = call["envelope"]
        payload = envelope.get("payload")
        offer = position in (start, end)
        displayed = turns[position]["text"]
        if (call.get("consultation_turn_id") != turns[position]["turn_id"]
                or envelope.get("action") != ("propose_scope_adjustment" if offer else "ask_questions")
                or not isinstance(payload, dict)):
            return False
        questions = payload.get("questions")
        if (not isinstance(questions, list) or not questions
                or not all(isinstance(q, str) and q.strip() and q in displayed for q in questions)):
            return False
        if offer:
            direction = payload.get("proposed_direction")
            if not isinstance(direction, str) or not direction.strip() or direction.strip() not in displayed:
                return False
        if position == start:
            pending = _ScopeAdjustment.from_offer(previous, turns[:start])
        elif not offer:
            if pending.latest_revision_reply(turns[:position], semantic_proposals=semantic) is None:
                return False
            pending = replace(pending, clarification=(position, canonical_sha256(turns[:position]), tuple(questions)))
    restored_inputs = _removed_scope_values(previous, current, "excluded_inputs")
    if not restored_inputs or pending.latest_revision_reply(prefix, semantic_proposals=semantic) != (
        prefix[-1]["turn_id"], "revise"
    ):
        return False
    if semantic:
        try:
            consultation_intent.validate_edit(previous, current, current_call["envelope"].get("revision_intent"),
                                              prefix[start + 1:])
        except ValueError:
            return False
        return True
    return (_valid_exclusion_revision(previous, current, prefix)
            and _recorded_revision(revised, pending, prefix, previous, restored_inputs) is True)


def _check_rejected_scope(calls, offer_indices, scope_fields, *, turns, indices, verified_customers, interactive=False):
    offers = [calls[i]["envelope"]["payload"] for i in offer_indices]
    if not any(offer.get(name) is not None for offer in offers for name in scope_fields):
        return
    for name in ("rejected_terms", "excluded_inputs", "rejected_external_tables"):
        previous = set()
        previous_index = None
        for index, offer in zip(offer_indices, offers, strict=True):
            values = offer.get(name) or []
            _require(isinstance(values, list) and all(isinstance(value, str) for value in values),
                     "The recorded offer exclusions must list names.")
            if name == "rejected_external_tables":
                terms = DecisionTerms.model_validate(offer.get("decision_terms"))
                values = [*values, *terms.rejected_external_tables]
            current = _scope_keys(values)
            _require(previous <= current or (name == "excluded_inputs" and verified_customers and previous_index is not None
                     and _recorded_exclusion_revision(calls, previous_index, index, turns, indices, interactive=interactive)),
                     "An offer cannot restore a previously rejected source, term or input.")
            previous, previous_index = current, index


class _PhysicalSource(Contract):
    columns: list[Text] = Field(min_length=1)
    source_url: Text | None
    license: Text | None
    external: bool
    availability: Literal["unverified", "static", "advance_published", "versioned"]
    availability_column: Text | None
    evidence: Text | None


class _Roles(Contract):
    identity: list[Text]
    origin: Text | None
    available_on: Text | None
    target_on: Text | None
    inputs: list[Text]
    outcomes: list[Text]


class _HistoricalInput(Contract):
    min_lag_days: int = Field(gt=0)
    availability: Literal["receipt_required", "documented_release"]
    evidence: Text


class _RegisteredTable(Contract):
    kind: Literal["logical_projection", "physical"]
    source_url: Text | None
    license: Text | None
    decision_time: Text | None
    decision_day_offset: int | None = None
    roles: _Roles
    lineage: dict[str, list[ColumnRef]]
    join_dependencies: dict[str, list[ColumnRef]] = Field(default_factory=dict)
    historical_inputs: dict[str, _HistoricalInput] = Field(default_factory=dict)
    review_conditions: list[Text]


class _SourceRegister(Contract):
    schema_version: Literal["consultation-design-sources.v1"]
    source_profile_sha256: SHA256
    physical_sources: dict[ID, _PhysicalSource]
    tables: dict[ID, _RegisteredTable]


@dataclass(frozen=True)
class CustomerDecision:
    # Canonical bytes avoid retaining mutable inputs supplied by any role.
    handoff_json: bytes
    proof_json: bytes
    evidence_json: bytes = b"{}"

    @property
    def handoff(self):
        return json.loads(self.handoff_json)

    @property
    def terms(self):
        return DecisionTerms.model_validate(self.handoff["decision_terms"]).model_dump(mode="json")

    @property
    def evidence(self):
        return {"handoff": self.handoff, "acceptance": json.loads(self.proof_json),
                **json.loads(self.evidence_json)}

    @property
    def blocked_sources(self):
        return _scope_keys([*self.terms["rejected_external_tables"],
                            *(self.handoff.get("rejected_external_tables") or []),
                            *(self.handoff.get("rejected_terms") or []),
                            *(self.handoff.get("open_hypotheses") or [])])

    @property
    def excluded_inputs(self):
        return _scope_keys([*(self.handoff.get("excluded_inputs") or []),
                            *(self.handoff.get("rejected_terms") or []),
                            *(self.handoff.get("open_hypotheses") or [])])

    def require_model(self):
        _require(self.handoff.get("recommended_track") in _MODEL_TRACKS
                 and self.handoff.get("ready_for_ontology") is True,
                 "The customer selected a rule or a data hold. No model design may be created.")

    def business_requirements(self, *, source_columns=()):
        refs = _refs(source_columns)
        terms = self.terms
        accepted = set(terms["accepted_external_tables"])
        rejected = self.blocked_sources
        _require(not (_scope_keys(accepted) & rejected), "An external source cannot be both accepted and rejected.")
        approved_signals = refs & _refs(terms["signal_columns"])
        excluded = self.excluded_inputs
        approved_signals = {(t, c) for t, c in approved_signals
                            if not _scope_keys((t,)) & rejected and not _scope_keys((c, f"{t}.{c}")) & excluded}
        return _register_requirements({
            "schema_version": _REQUIREMENTS, "handoff": self.handoff,
            "acceptance": json.loads(self.proof_json), "source_columns": _pairs(refs),
            "input_aliases": sorted(f"{t}.{c}" for t, c in approved_signals),
            "historical_aliases": sorted(f"{t}.{c}" for t, c in approved_signals & _refs(terms["outcome_columns"])),
            "target_aliases": sorted(_aliases(_refs(terms["outcome_columns"]))),
        })


def bind_customer_decision(handoff, *, consultation_receipt, transcript):
    """Resolve an accepted offer against the broker envelopes and customer-owned turn."""
    from harness.broker.service import _SCOPE_DETAIL_FIELDS, _SCOPE_FIELDS, _explicit_decline, _plain_acceptance

    receipt = _data(consultation_receipt)
    raw = _data(transcript)
    turns = raw.get("turns") if isinstance(raw, dict) else raw
    if isinstance(transcript, Transcript) and isinstance(receipt, dict):
        # Loading a Transcript can fill optional keys absent from the recorded turns.
        candidates = (transcript.model_dump(mode="json", exclude_unset=True)["turns"],
                      transcript.model_dump(mode="json", exclude_none=True)["turns"], turns)
        turns = next((value for value in candidates if canonical_sha256(value) == receipt.get("transcript_prefix_sha256")), turns)
    _require(isinstance(receipt, dict) and isinstance(turns, list)
             and receipt.get("handoff_accepted") is True and isinstance(receipt.get("calls"), list) and receipt["calls"]
             and receipt.get("transcript_prefix_sha256") == canonical_sha256(turns),
             "A received, completed consultation and its original transcript are required.")
    calls = receipt["calls"]
    envelopes = [_checked_envelope(call, "consultation") for call in calls]
    final = envelopes[-1]
    handoff = final.get("payload") if handoff is None else _data(handoff)
    _require(isinstance(handoff, dict) and final.get("action") == "submit_consultation_handoff"
             and canonical_sha256(final.get("payload")) == canonical_sha256(handoff)
             and handoff.get("ready_for_training") is False,
             "The proposed handoff differs from the accepted consultation.")
    ConsultationHandoff.model_validate(handoff)
    _require(all(isinstance(turn, dict) and isinstance(turn.get("turn_id"), str) for turn in turns),
             "The consultation transcript must contain recorded turns with IDs.")
    indices = {t["turn_id"]: n for n, t in enumerate(turns)}
    _require(len(indices) == len(turns), "The consultation transcript contains duplicate turn IDs.")
    customers = [(i, t) for i, t in enumerate(turns) if t.get("role") == "customer"]
    sources = set(handoff["source_turn_ids"])
    _require(len(sources) == len(handoff["source_turn_ids"]) and sources <= {turn["turn_id"] for _, turn in customers},
             "The handoff must cite visible customer turns.")
    customer_calls = receipt.get("customer_calls")
    interactive = receipt.get("customer_source") == "human"
    if interactive:
        _require(customer_calls is None and receipt.get("customer_turn_hashes") == [
            canonical_sha256(turn) for _, turn in customers
        ], "The transcript differs from the recorded customer turn.")
    elif customer_calls is not None:
        _require(isinstance(customer_calls, list) and len(customer_calls) == len(customers),
                 "The receipt must cover each recorded customer turn.")
        for call, (_, turn) in zip(customer_calls, customers, strict=True):
            envelope = _checked_envelope(call, "customer_simulator")
            payload = envelope.get("payload")
            _require(envelope.get("action") == "customer_turn" and isinstance(payload, dict)
                     and payload.get("utterance") == turn.get("text")
                     and payload.get("scope_response") == turn.get("scope_response"),
                     "The transcript differs from the recorded customer turn.")
    _require(customers, "The latest customer turn must accept the displayed offer.")
    index, customer = customers[-1]
    offer_indices = [i for i, envelope in enumerate(envelopes) if envelope.get("action") == "propose_scope_adjustment"]
    offer_id = calls[offer_indices[-1]].get("consultation_turn_id") if offer_indices else None
    _require(isinstance(offer_id, str) and customer["turn_id"] in sources and index > 0
             and turns[index - 1]["turn_id"] == offer_id and turns[index - 1].get("role") == "consultation",
             "The latest customer decision must accept the exact offer cited by this handoff.")
    displayed = turns[index - 1].get("text")
    response = customer.get("scope_response")
    _require(isinstance(displayed, str) and isinstance(customer.get("text"), str) and (
        _plain_acceptance(customer["text"], displayed) if response is None else
        isinstance(response, dict) and response.get("proposal_turn_id") == offer_id
        and response.get("choice") == "accept" and not _explicit_decline(customer["text"])
    ), "The latest customer turn must accept the displayed offer.")
    _require(all(isinstance(envelopes[i].get("payload"), dict) for i in offer_indices),
             "Supply the recorded consultation offers.")
    previous_offer = None
    for i in offer_indices:
        current = envelopes[i]
        if "redisplayed_offer_request_id" in current:
            _require(interactive and previous_offer is not None
                     and isinstance(current.get("redisplayed_offer_request_id"), str)
                     and bool(current["redisplayed_offer_request_id"])
                     and current.get("redisplayed_offer_request_id") == envelopes[previous_offer].get("request_id"),
                     "A redisplayed offer must cite the preceding original offer.")
            old = envelopes[previous_offer]["payload"]
            before = indices.get(calls[previous_offer].get("consultation_turn_id"))
            after = indices.get(calls[i].get("consultation_turn_id"))
            _require(isinstance(before, int) and isinstance(after, int) and before + 2 <= after < len(turns)
                     and turns[before]["role"] == turns[after]["role"] == "consultation"
                     and turns[before + 1]["role"] == "customer"
                     and turns[after - 1]["role"] == "customer"
                     and isinstance(old.get("source_turn_ids"), list)
                     and all(isinstance(ref, str) for ref in old["source_turn_ids"])
                     and turns[before + 1].get("scope_response") == {
                         "proposal_turn_id": turns[before]["turn_id"], "choice": "revise"
                     }, "A redisplayed offer needs its recorded customer clarification.")
            expected = {**old, "source_turn_ids": list(dict.fromkeys([
                *old["source_turn_ids"], turns[after - 1]["turn_id"]
            ]))}
            _require(current["payload"] == expected and turns[after]["text"] == turns[before]["text"],
                     "A redisplayed offer must preserve the complete original scope.")
        previous_offer = i
    _check_rejected_scope(calls, offer_indices, _SCOPE_DETAIL_FIELDS, turns=turns, indices=indices,
                          verified_customers=interactive or customer_calls is not None, interactive=interactive)
    offer = envelopes[offer_indices[-1]]["payload"]
    if final.get("source") == "accepted_offer":
        _require(index == len(turns) - 1 and offer_indices[-1] == len(envelopes) - 2
                 and response == {"proposal_turn_id": offer_id, "choice": "accept"}
                 and final.get("offer_request_id") == envelopes[-2].get("request_id")
                 and matches_consultation_offer(displayed, offer),
                 "The displayed offer differs from the accepted consultation.")
    terms = handoff.get("decision_terms")
    _require(isinstance(terms, dict)
             and all(canonical_sha256(offer.get(key)) == canonical_sha256(handoff.get(key)) for key in _SCOPE_FIELDS)
             and isinstance(offer.get("proposed_direction"), str) and bool(offer["proposed_direction"].strip())
             and offer["proposed_direction"].strip() in displayed,
             "The offered terms and the accepted handoff differ.")
    questions = offer.get("questions")
    _require(questions is None or (isinstance(questions, list) and all(
        isinstance(question, str) and question in displayed for question in questions
    )), "The transcript does not display the recorded offer questions.")
    verified_terms = DecisionTerms.model_validate(terms)
    if verified_terms.input_timing:
        from harness.broker import consultation_intent

        _require(interactive and consultation_intent.authored_input_timing(
            verified_terms, turns[:index - 1], offer.get("source_turn_ids") or (),
        ), "Input timing must cite an earlier, recorded customer statement.")
    proof = {"proposal_turn_id": offer_id, "customer_turn_id": customer["turn_id"],
             "handoff_sha256": canonical_sha256(handoff), "transcript_sha256": canonical_sha256(turns),
             "consultation_receipt_sha256": canonical_sha256(receipt)}
    return CustomerDecision(canonical_json(handoff), canonical_json(proof),
                            canonical_json({"consultation_receipt": receipt, "transcript": turns}))


@dataclass(frozen=True)
class DesignAgreement:
    decision: CustomerDecision
    profile_json: bytes
    register_json: bytes

    @property
    def profile(self):
        return json.loads(self.profile_json)

    @property
    def register(self):
        return _SourceRegister.model_validate_json(self.register_json)

    def marker(self):
        return {"requirements_sha256": canonical_sha256(self.business_requirements()),
                "profile_sha256": canonical_sha256(self.profile), "register_sha256": canonical_sha256(json.loads(self.register_json))}

    def business_requirements(self):
        register = self.register
        allowed = {(t, column) for t, data in register.physical_sources.items() for column in data.columns}
        result = self.decision.business_requirements(source_columns=_pairs(allowed))
        handoff, terms = self.decision.handoff, self.decision.terms
        accepted = set(terms["accepted_external_tables"])
        outcomes = _refs(terms["outcome_columns"])
        explicit_scope = any(handoff.get(name) is not None for name in (
            "accepted_terms", "rejected_terms", "rejected_external_tables", "excluded_inputs", "open_hypotheses",
        ))
        signals = _refs(terms["signal_columns"]) if explicit_scope else allowed
        rejected = _registered_rejections(self.decision, register)
        excluded = self.decision.excluded_inputs
        inputs, targets = set(), set(result["target_aliases"])
        for table_id, table in register.tables.items():
            for name in table.roles.inputs:
                refs = _refs(table.lineage[name])
                used = refs | _refs(table.join_dependencies.get(name, []))
                permitted = signals | outcomes if name in table.historical_inputs else signals - outcomes
                if (refs <= permitted
                        and not (_scope_keys(_aliases(used | {(table_id, name)})) & excluded)
                        and all(t not in rejected and (not register.physical_sources[t].external or t in accepted)
                                for t, _ in used)):
                    inputs.update({name, f"{table_id}.{name}"})
                    inputs.update(f"{t}.{c}" for t, c in refs)
            for name in table.roles.outcomes:
                if _refs(table.lineage[name]) == outcomes:
                    targets.update({name, f"{table_id}.{name}"})
        result.update(input_aliases=sorted(inputs), target_aliases=sorted(targets))
        return _register_requirements(result)


def _registered_rejections(decision, register):
    rejected = decision.blocked_sources
    return {table_id for table_id, source in register.physical_sources.items()
            if _scope_keys(name for name in (table_id, source.source_url) if name is not None) & rejected}


def prepare_design_agreement(handoff, *, consultation_receipt, transcript, source_profile, source_register):
    """The service supplies both evidence chains independently of the proposed design."""
    from .onboard_agent import _SourceProfile, _source_index

    decision = bind_customer_decision(handoff, consultation_receipt=consultation_receipt, transcript=transcript)
    decision.require_model()
    profile = _SourceProfile.model_validate(source_profile)
    physical = _source_index(profile)
    register = _SourceRegister.model_validate(source_register)
    _require(register.source_profile_sha256 == canonical_sha256(source_profile)
             and register.tables.keys() == physical.keys(), "Registered sources differ from the design profile.")
    declared = {(t, c) for t, src in register.physical_sources.items() for c in src.columns}
    for source in register.physical_sources.values():
        _require(not source.availability_column or source.availability_column in source.columns,
                 "A source availability clock must be a registered physical column.")
    for t, table in register.tables.items():
        roles = table.roles
        pool = set(roles.identity + roles.inputs + roles.outcomes) | {k for k in
               (roles.origin, roles.available_on, roles.target_on) if k is not None}
        _require(table.lineage.keys() == {col.name for col in physical[t].columns} and pool <= table.lineage.keys()
                 and not set(roles.inputs) & set(roles.outcomes)
                 and table.join_dependencies.keys() <= table.lineage.keys() and table.historical_inputs.keys() <= set(roles.inputs)
                 and all(_refs(refs) <= declared for refs in (*table.lineage.values(), *table.join_dependencies.values())),
                 "The registered view must map its columns and roles to known physical fields.")
    terms = decision.terms
    row_table = terms.get("row_grain_table")
    if row_table is not None:
        _require(set(physical) == {row_table} == set(register.physical_sources)
                 and not physical[row_table].external and not register.physical_sources[row_table].external
                 and register.tables[row_table].kind == "physical"
                 and not register.tables[row_table].roles.identity
                 and not any(getattr(register.tables[row_table].roles,k) for k in ("origin","available_on","target_on"))
                 and not register.tables[row_table].join_dependencies and not register.tables[row_table].historical_inputs,
                 "Registered row-grain must be the single physical local observation table without a fabricated key.")
    _require(all(_refs(terms[k]) <= declared for k in ("grain_columns", "signal_columns", "outcome_columns"))
             and (terms["grain_columns"] or row_table is not None) and terms["outcome_columns"],
             "An accepted outcome and grain must resolve to actual registered source columns.")
    accepted = set(terms["accepted_external_tables"])
    rejected = _registered_rejections(decision, register)
    _require(not accepted & rejected
             and accepted <= {t for t, data in register.physical_sources.items() if data.external},
             "An accepted external source must be registered independently.")
    _require(all(t not in rejected for key in ("grain_columns", "signal_columns", "outcome_columns")
                 for t, _ in _refs(terms[key])), "An accepted decision term uses a rejected source.")
    return DesignAgreement(decision, canonical_json(source_profile), canonical_json(source_register))


def check_marker(marker, agreement):
    _require((marker is None and agreement is None) or
             (isinstance(agreement, DesignAgreement) and marker == agreement.marker()),
             "Supply the original accepted consultation and registered sources for this design context.")


def validate_broker_agreement(action, payload, inputs):
    """Check operational block settings against a server-bound business requirements artifact."""
    requirements = [i["content"] for i in inputs if i["kind"] == "business_requirements"]
    bound = [r for r in requirements if r.get("schema_version") == _REQUIREMENTS]
    for req in requirements:
        handoff = req.get("handoff", req)
        if handoff.get("recommended_track") in _STOP_TRACKS:
            _require(action != "propose_plan", "Rules and data holds cannot create a model plan.")
        if handoff.get("decision_terms") is not None:
            _require(req in bound, "A model author cannot supply its own customer acceptance.")
    if not bound:
        return
    _require(len(bound) == 1, "Supply one accepted set of decision terms.")
    req = bound[0]
    with _issued_lock:
        _require(canonical_sha256(req) in _issued, "This business requirement was not issued from verified consultation evidence.")
    handoff = req["handoff"]
    proof = req.get("acceptance", {})
    _require(proof.get("handoff_sha256") == canonical_sha256(handoff)
             and all(proof.get(k) for k in ("proposal_turn_id", "customer_turn_id", "consultation_receipt_sha256", "transcript_sha256")),
             "The model design is not bound to the accepted handoff.")
    if action != "propose_plan":
        return
    item = _data(payload)
    terms = DecisionTerms.model_validate(handoff["decision_terms"]).model_dump(mode="json")
    _require(handoff.get("recommended_track") in _MODEL_TRACKS and item["proposed_action"] == terms["action"]
             and item["grain"] == handoff["proposed_grain"], "The model design changed the agreed action or grain.")
    _require(item["target"] in req["target_aliases"], "The proposed target is not the accepted registered outcome.")
    seen = set()
    for block in item["blocks"]:
        settings = {s["name"]: s["value"] for s in block["settings"]}
        for setting in block["settings"]:
            key, value = setting["name"], setting["value"]
            if key in _CHOICES:
                expected = terms[key]
                _require((type(value) is bool) == (type(expected) is bool),
                         "Decision settings must preserve the agreed value type.")
                _require(value == expected and expected is not None, f"Model design changed the agreed {key}.")
                seen.add(key)
            if key == "features":
                _require(isinstance(value, str) and bool(value.strip()), "State registered feature names.")
                names = {name.strip() for name in value.split(",")}
                _require(names <= set(req["input_aliases"]), "The block uses an unregistered or unaccepted input.")
                if names & set(req["historical_aliases"]):
                    lag = settings.get("feature_lag_days")
                    _require(type(lag) is int and lag >= 1 and settings.get("feature_available_by_origin") is True,
                             "An outcome-derived raw signal needs a positive past window and decision-time receipt.")
    _require({key for key in _CHOICES if terms[key] is not None} <= seen,
             "The proposed blocks omit an accepted operational setting.")


_WALL_TIME = re.compile(r"(?<![+\-:\d])([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?![:\d])")
_KOREAN_TIME = re.compile(r"(오전|오후)?\s*(?<!\d)([01]?\d|2[0-3])\s*시(?:\s*([0-5]?\d)\s*분|\s*(반))?")
_ZONE = re.compile(r"(?:UTC|GMT)?[+-](?:0\d|1\d|2[0-3]):?[0-5]\d|"
                   r"\b[A-Za-z_]+/[A-Za-z_]+(?:/[A-Za-z_]+)?\b|\b(?:[A-Z]{2,5})\b")
_DAY_OFFSETS = {
    -1: r"전날|전일|하루\s*전|날짜\s*전일|previous\s+(?:business\s+|calendar\s+)?day|day\s+before|prior\s+day",
    0: (r"당일|같은\s*날|(?:해당일|대상일)(?!\s*(?:의\s*)?(?:전날|전일|하루\s*전|다음\s*날|익일|하루\s*후))"
        r"|same\s+day|target\s+day|service\s+day|current\s+day|today"),
    1: r"다음\s*날|익일|하루\s*후|next\s+(?:business\s+|calendar\s+)?day|day\s+after|following\s+day",
}


def _clock_parts(value):
    value = unicodedata.normalize("NFKC", value.strip()).replace("−", "-")
    zones = {z.removeprefix("UTC").removeprefix("GMT").replace(":", "") or "+0000"
             for z in _ZONE.findall(value) if z not in {"AM", "PM"}}
    times = {(int(h), int(m), int(s or "0")) for h, m, s in _WALL_TIME.findall(value)}
    for period, hour, minute, half in _KOREAN_TIME.findall(value):
        h = int(hour)
        if period and not 1 <= h <= 12:
            return set(), zones, set()
        if period:
            h = h % 12 + (12 if period == "오후" else 0)
        times.add((h, 30 if half else int(minute or "0"), 0))
    offsets = {int(x.replace(" ", "")) for x in re.findall(r"(?i)(?<!\w)D\s*([+-]\s*\d+)(?!\d)", value)}
    offsets.update(offset for offset, pattern in _DAY_OFFSETS.items() if re.search(pattern, value, flags=re.I))
    return times, zones, offsets


def _clock_matches(accepted, registered, registered_offset=None):
    if accepted.strip() == registered.strip() and registered_offset is None:
        return True
    times, zones, offsets = _clock_parts(accepted)
    expected_times, expected_zones, expected_offsets = _clock_parts(registered)
    if registered_offset is not None:
        expected_offsets.add(registered_offset)
    if not times or times != expected_times or len(times) != 1:
        return False
    if zones and expected_zones and zones != expected_zones:
        return False
    return len(offsets) <= 1 and len(expected_offsets) <= 1 and (not offsets or offsets == expected_offsets)


def _feature_columns(recipe):
    """Resolve the input columns used by each recipe feature before any rows exist."""
    result = {f.column: {(i.table_id, i.column) for i in f.inputs} for f in recipe.features}
    for feature in recipe.temporal_features or []:
        if feature.source in result:
            result[feature.column] = result[feature.source]
        else:
            name = (feature.source or (recipe.target_on if feature.calendar_from == "target_on" else recipe.origin))
            result[feature.column] = {(recipe.observation_table, name)}
    return result


def _lineage(register, fields):
    return {ref for table_id, column in fields for ref in _refs(register.tables[table_id].lineage[column])}


def _check_external(agreement, recipe, chosen):
    register = agreement.register
    features = _feature_columns(recipe)
    selected = {ref for name in chosen for ref in features[name]}
    lineage = _lineage(register, selected)
    join_dependencies = {ref for t, c in selected for ref in _refs(register.tables[t].join_dependencies.get(c, []))}
    _require(not _scope_keys(_aliases(lineage | selected | join_dependencies) | set(chosen)) & agreement.decision.excluded_inputs,
             "A model input uses a customer-excluded field.")
    observed = {t for t, _ in lineage | join_dependencies if register.physical_sources[t].external}
    active_sources = {t for t, source in recipe.sources.items() if not source.inventory_only}
    rejected = _registered_rejections(agreement.decision, register)
    _require(not {t for t, _ in lineage | join_dependencies} & rejected,
             "A model input uses a rejected source.")
    for table_id in active_sources:
        table = register.tables[table_id]
        if table.kind == "physical" and table_id in register.physical_sources and register.physical_sources[table_id].external:
            _require(table_id in observed, "A joined external table must be used by the accepted feature set.")
    _require(observed == set(agreement.decision.terms["accepted_external_tables"]) and not observed & rejected,
             "The active external inputs differ from the customer's accepted sources.")
    joins = {j.table_id: j for j in recipe.asof_joins or []}
    for name in observed:
        source = register.physical_sources[name]
        _require(source.source_url and source.evidence and source.availability != "unverified",
                 "An active external source requires registered publication or static provenance.")
        if source.availability == "versioned" or source.availability_column:
            join = joins.get(name)
            _require(join is not None and source.availability_column
                     and join.availability_column == source.availability_column,
                     "The external source must use its registered release clock in an as-of join.")
            if register.tables[recipe.observation_table].decision_time:
                _require(bool(join.origin_time_column), "An intraday external release needs the decision timestamp.")
    return selected


def check_recipe_agreement(agreement, recipe):
    """Validate identity, clocks, target lineage, control settings and actual input usage."""
    from .onboard import OnboardRecipe, _identity

    recipe = recipe if isinstance(recipe, OnboardRecipe) else OnboardRecipe.model_validate(recipe)
    agreement.decision.require_model()
    terms, reg = agreement.decision.terms, agreement.register
    obs = recipe.observation_table
    _require(recipe.sources.keys() == reg.tables.keys() and obs in reg.tables,
             "The recipe must use the separately registered source inventory.")
    table, roles = reg.tables[obs], reg.tables[obs].roles
    for name, source in recipe.sources.items():
        record = reg.tables[name]
        _require(source.source_url == (record.source_url or "unverified") and source.license == record.license,
                 f"Source URL or license differs from independent provenance for {name}.")
    _require((recipe.origin, recipe.available_on, recipe.target_on) == (roles.origin, roles.available_on, roles.target_on)
             and recipe.target in roles.outcomes, "The recipe uses unregistered clocks or an unapproved outcome role.")
    _require(not table.decision_time or _clock_matches(terms["decision_time"], table.decision_time, table.decision_day_offset),
             "The registered decision clock differs from the customer's cutoff.")
    keys = set(_identity(recipe)) | {recipe.origin}
    if recipe.grain_aggregation:
        keys.add(recipe.grain_aggregation.date_column)
    _require((recipe.grain_aggregation is not None or set(recipe.identity) == set(roles.identity))
             and _lineage(reg, {(obs, k) for k in keys}) == _refs(terms["grain_columns"]),
             "The actual decision grain differs from the accepted physical dimensions.")
    _require(_refs(table.lineage[recipe.target]) == _refs(terms["outcome_columns"]),
             "The physical outcome lineage differs from the accepted outcome.")
    if terms["capacity"] is not None:
        _require(recipe.capacity == terms["capacity"], "The recipe changed the accepted capacity.")
    if recipe.decision_policy is not None:
        for name in ("miss_cost", "false_alarm_cost"):
            _require(terms[name] is not None and getattr(recipe.decision_policy, name) == terms[name],
                     f"The recipe decision policy invents or changes {name}.")
    elif recipe.task == "binary":
        _require(terms["miss_cost"] is None and terms["false_alarm_cost"] is None,
                 "The binary recipe omits an agreed decision cost.")
    for feature in recipe.features:
        _require(all(i.column in reg.tables[i.table_id].roles.inputs for i in feature.inputs),
                 "A model input uses an outcome-only or unregistered input field.")
        for field in feature.inputs:
            table = reg.tables[field.table_id]
            if _refs(table.lineage[field.column]) & _refs(terms["outcome_columns"]):
                _require(field.column in table.historical_inputs,
                         "An outcome-derived input needs an independently registered positive lag and publication rule.")
    chosen = _feature_columns(recipe)
    selected = _check_external(agreement, recipe, chosen)
    signals = _refs(terms["signal_columns"])
    _require(signals <= _lineage(reg, selected), "The design omits an accepted comparison or decision signal.")
    return recipe


def check_advice_agreement(agreement, recipe, advice):
    from .onboard import _lab_spec

    _require(recipe is not None, "This consultation-bound proposal needs the checked recipe.")
    recipe = check_recipe_agreement(agreement, recipe)
    spec = _lab_spec(recipe)
    advice = _data(advice)
    _require(advice["task"] == spec.task and advice["target"] == _data(spec.target),
             "The proposal changes the accepted recipe's task or outcome.")
    approved = {f.column: _data(f) for f in spec.features}
    chosen = {f["column"] for f in advice["features"]}
    _require(all(approved.get(f["column"]) == f for f in advice["features"])
             and set(advice["families"]) <= set(spec.families), "Model advice exceeds the checked recipe.")
    deliver = advice.get("recommended_delivery")
    if deliver not in {"rule_only", "needs_enrichment"}:
        _require((spec.baseline_feature is None or spec.baseline_feature in chosen)
                 and set(spec.rule_baselines or []) <= chosen, "The proposal removed an agreed comparator input.")
        selected = _check_external(agreement, recipe, chosen)
        _require(_refs(agreement.decision.terms["signal_columns"]) <= _lineage(agreement.register, selected),
                 "The model proposal removed an accepted decision signal.")
    if advice.get("decision_policy") is not None:
        from .contract import DecisionPolicy
        _require(DecisionPolicy.model_validate(advice["decision_policy"]) == spec.decision_policy,
                 "The model proposal changed the accepted costs.")
    return spec


def check_catalog_agreement(agreement, recipe, ontology):
    from .contract import _ancestors, _properties
    from .onboard import _lab_spec

    register = agreement.register
    profile = {t["table_id"]: t for t in agreement.profile["tables"]}
    catalog = {t.table_id: t for t in ontology.inventory if t.kind == "table"}
    _require(catalog.keys() == register.tables.keys(), "Ontology tables differ from the registered design profile.")
    for name, t in catalog.items():
        source, p = register.tables[name], profile[name]
        _require(t.source_url == (source.source_url or "unverified") and t.license == source.license
                 and t.sha256 == p["sha256"] and t.rows == p["rows"]
                 and {c.name for c in t.columns} == {c["name"] for c in p["columns"]},
                 "Ontology source metadata differs from the registered physical or logical table.")
    props, spec = _properties(ontology), _lab_spec(recipe)
    pairs = {((s.entity_id, s.property), frozenset(_feature_columns(recipe)[s.column])) for s in spec.features}
    pairs.add(((spec.target.entity_id, spec.target.property), frozenset({(recipe.observation_table, recipe.target)})))
    for key, expected in pairs:
        _require(key in props, "A recipe property is absent from its ontology.")
        lineage = {s for p in _ancestors(props, key) for s in _refs(props[p][1].sources)}
        _require(lineage == expected, "Ontology property lineage differs from its actual recipe source columns.")


def validate_design_package(agreement, *, recipe, ontology, proposal, broker_proposal, spec=None):
    """Check all four native contracts; this result is a design review and cannot authorize fitting."""
    from harness.broker.dto import ModelDesignProposal
    from harness.service_ontology.catalog import ServiceOntology
    from . import model_design, onboard_agent
    from .contract import LabSpec
    from .onboard import OnboardRecipe, _lab_spec

    brief = agreement.decision.handoff["customer_brief"]
    ctx = onboard_agent.build_onboard_context(agreement.profile, brief=brief, agreement=agreement)
    checked = OnboardRecipe.model_validate(onboard_agent.validate_recipe(ctx, _data(recipe), agreement=agreement))
    catalog = ServiceOntology.model_validate(_data(ontology))
    approved = _lab_spec(checked)
    model_ctx = model_design.build_context(catalog, brief=brief, task=approved.task, task_id=approved.task_id,
                                        agreement=agreement, recipe=checked)
    advice = model_design.validate_proposal(model_ctx, _data(proposal), agreement=agreement, recipe=checked)
    applied = model_design.apply_proposal(approved, model_ctx, advice, ontology=catalog,
                                       agreement=agreement, recipe=checked)
    if spec is not None:
        _require(LabSpec.model_validate(_data(spec)) == applied, "The submitted LabSpec differs from the applied proposal.")
    broker = ModelDesignProposal.model_validate(_data(broker_proposal))
    _require(broker.action == "propose_plan", "Only a proposed model plan can complete a design package.")
    req = agreement.business_requirements()
    req["target_aliases"] = sorted({checked.target, f"{checked.observation_table}.{checked.target}",
                                    f"{applied.target.entity_id}.{applied.target.property}"})
    feature_names = {f.column for f in applied.features}
    used_fields = _check_external(agreement, checked, feature_names)
    req["input_aliases"] = sorted(feature_names | {f"{t}.{c}" for t, c in used_fields | _lineage(agreement.register, used_fields)})
    validate_broker_agreement(broker.action, broker.payload,
                              [{"kind": "business_requirements", "content": _register_requirements(req)}])
    from .contract import FAMILIES
    known = set().union(*FAMILIES.values())
    blocks = {block.block_id for block in broker.payload.blocks}
    _require((blocks & known) == set(applied.families), "Broker model families differ from the applied LabSpec.")
    baselines = set(applied.rule_baselines or []) | ({applied.baseline_feature} if applied.baseline_feature else set())
    if baselines and agreement.decision.terms["signal_columns"]:
        columns = _feature_columns(checked)
        base_refs = _lineage(agreement.register, {ref for name in baselines for ref in columns[name]})
        # Forecast rules may use historical outcomes without declaring the current outcome as an input signal.
        historical = {feature.column for feature in checked.temporal_features or ()
                      if feature.source == checked.target and feature.clock in (None, "target_on")}
        registered_outcome = _refs(agreement.decision.terms["outcome_columns"])
        historical_comparison = (checked.task == "regression" and baselines <= historical
                                 and base_refs == registered_outcome)
        _require(bool(base_refs & _refs(agreement.decision.terms["signal_columns"])) or historical_comparison,
                 "The native comparison uses no agreed decision signal.")
    for block in broker.payload.blocks:
        for setting in block.settings:
            if setting.name == "baseline_feature":
                _require(setting.value in baselines, "The block comparison uses an unapproved baseline.")
    reg = agreement.register
    active = [name for name, src in checked.sources.items() if not src.inventory_only]
    planned = [name for name in active if reg.tables[name].kind == "logical_projection"]
    conditions = list(dict.fromkeys(c for name in active for c in reg.tables[name].review_conditions))
    if planned:
        conditions.append("Materialize and independently reprofile the reviewed logical views before execution.")
    if any(reg.tables[t].historical_inputs[c].availability == "receipt_required"
           for t, c in used_fields if c in reg.tables[t].historical_inputs):
        conditions.append("Verify the actual historical-input release or receipt before each decision instant.")
    if not reg.tables[checked.observation_table].decision_time:
        conditions.append("Confirm the operating decision clock against the registered source.")
    else:
        t = reg.tables[checked.observation_table]
        _, zones, offsets = _clock_parts(agreement.decision.terms["decision_time"])
        if (_clock_parts(t.decision_time)[1] and not zones) or (t.decision_day_offset is not None and not offsets):
            conditions.append("Confirm the implicit timezone or relative operating day with the customer.")
    if agreement.decision.terms["capacity"] is None:
        conditions.append("The customer has not agreed a numeric operating capacity.")
    if not baselines:
        conditions.append("The selected comparison has no measured rule input in this LabSpec.")
    if agreement.decision.terms["miss_cost"] is not None and applied.decision_policy is None:
        conditions.append("The LabSpec does not implement the agreed decision costs for this task.")
    return {"schema_version": "consultation-design-check.v1", "validation_scope": "metadata_only",
            "execution_ready": False, "training_performed": False, "logical_tables": planned,
            "physical_profile_tables": [n for n in active if n not in planned],
            "status": "review_required" if conditions else "design_validated", "review_conditions": conditions,
            "decision_binding": agreement.marker(), "accepted_handoff_sha256": canonical_sha256(agreement.decision.handoff),
            "recipe_sha256": canonical_sha256(_data(checked)), "lab_spec_sha256": canonical_sha256(_data(applied)),
            "proposal_sha256": canonical_sha256(advice), "broker_proposal_sha256": canonical_sha256(_data(broker))}
