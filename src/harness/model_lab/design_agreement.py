"""Bind a metadata-only design to the consultation receipt and separately registered sources."""

import json
import re
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Literal

from pydantic import Field

from harness.contracts.common import Contract, ID, SHA256, Text, canonical_json, canonical_sha256
from harness.contracts.consultation import DecisionTerms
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

    @property
    def handoff(self):
        return json.loads(self.handoff_json)

    @property
    def terms(self):
        return DecisionTerms.model_validate(self.handoff["decision_terms"]).model_dump(mode="json")

    def require_model(self):
        _require(self.handoff.get("recommended_track") in _MODEL_TRACKS
                 and self.handoff.get("ready_for_ontology") is True,
                 "The customer selected a rule or a data hold. No model design may be created.")

    def business_requirements(self, *, source_columns=()):
        refs = _refs(source_columns)
        terms = self.terms
        accepted = set(terms["accepted_external_tables"])
        rejected = set(terms.get("rejected_external_tables", []))
        _require(not (accepted & rejected), "An external source cannot be both accepted and rejected.")
        approved_signals = refs & _refs(terms["signal_columns"])
        approved_signals = {(t, c) for t, c in approved_signals if t not in rejected}
        return _register_requirements({
            "schema_version": _REQUIREMENTS, "handoff": self.handoff,
            "acceptance": json.loads(self.proof_json), "source_columns": _pairs(refs),
            "input_aliases": sorted(f"{t}.{c}" for t, c in approved_signals),
            "historical_aliases": sorted(f"{t}.{c}" for t, c in approved_signals & _refs(terms["outcome_columns"])),
            "target_aliases": sorted(_aliases(_refs(terms["outcome_columns"]))),
        })


def bind_customer_decision(handoff, *, consultation_receipt, transcript):
    """Resolve an accepted offer against the broker envelopes and customer-owned turn."""
    receipt = consultation_receipt
    turns = transcript.get("turns") if isinstance(transcript, dict) else transcript
    _require(isinstance(handoff, dict) and isinstance(receipt, dict) and isinstance(turns, list)
             and receipt.get("handoff_accepted") is True and receipt.get("calls")
             and receipt.get("transcript_prefix_sha256") == canonical_sha256(turns),
             "A received, completed consultation and its original transcript are required.")
    from harness.contracts.consultation import ConsultationHandoff

    ConsultationHandoff.model_validate(handoff)
    calls = receipt["calls"]
    for call in calls:
        envelope = call["envelope"]
        _require(envelope.get("actor") == "consultation"
                 and call.get("envelope_sha256") == canonical_sha256(envelope),
                 "Consultation receipt does not match the broker envelope.")
        if "receipt_sha256" in call:
            _require(call["receipt_sha256"] == canonical_sha256({k: v for k, v in call.items() if k != "receipt_sha256"}),
                     "The recorded consultation receipt changed.")
    final = calls[-1]["envelope"]
    _require(final.get("action") == "submit_consultation_handoff" and final.get("payload") == handoff
             and handoff.get("ready_for_training") is False,
             "The proposed handoff differs from the accepted consultation.")
    indices = {t["turn_id"]: n for n, t in enumerate(turns)}
    _require(len(indices) == len(turns), "The consultation transcript contains duplicate turn IDs.")
    customers = [(i, t) for i, t in enumerate(turns) if t.get("role") == "customer"]
    _require(customers and isinstance(customers[-1][1].get("scope_response"), dict),
             "The latest customer turn must accept the displayed offer.")
    index, customer = customers[-1]
    response = customer["scope_response"]
    offer_id = response.get("proposal_turn_id")
    offers = [call for call in calls if call["envelope"].get("action") == "propose_scope_adjustment"]
    _require(offers and offers[-1].get("consultation_turn_id") == offer_id
             and response.get("choice") == "accept"
             and customer["turn_id"] in handoff["source_turn_ids"] and index > 0
             and turns[index - 1]["turn_id"] == offer_id and turns[index - 1]["role"] == "consultation",
             "The latest customer decision must accept the exact offer cited by this handoff.")
    offer = offers[-1]["envelope"]["payload"]
    terms = handoff.get("decision_terms")
    _require(isinstance(terms, dict)
             and all(offer.get(key) == handoff.get(key) for key in (
                 "recommended_track", "proposed_direction", "proposed_grain", "decision_terms",
                 "adjustment_reason", "enrichment_suggestions", "infeasible_requests",
                 "required_additional_data", "data_evidence_ids", "unobserved_signals",
             )) and offer.get("proposed_direction") and offer["proposed_direction"] in turns[index - 1]["text"],
             "The offered terms and the accepted handoff differ.")
    DecisionTerms.model_validate(terms)
    proof = {"proposal_turn_id": offer_id, "customer_turn_id": customer["turn_id"],
             "handoff_sha256": canonical_sha256(handoff), "transcript_sha256": canonical_sha256(turns),
             "consultation_receipt_sha256": canonical_sha256(receipt)}
    return CustomerDecision(canonical_json(handoff), canonical_json(proof))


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
        accepted = set(self.decision.terms["accepted_external_tables"])
        outcomes = _refs(self.decision.terms["outcome_columns"])
        inputs, targets = set(), set(result["target_aliases"])
        for table_id, table in register.tables.items():
            for name in table.roles.inputs:
                refs = _refs(table.lineage[name])
                if ((not refs & outcomes or name in table.historical_inputs)
                        and all(not register.physical_sources[t].external or t in accepted for t, _ in refs)):
                    inputs.update({name, f"{table_id}.{name}"})
                    inputs.update(f"{t}.{c}" for t, c in refs)
            for name in table.roles.outcomes:
                if _refs(table.lineage[name]) == outcomes:
                    targets.update({name, f"{table_id}.{name}"})
        result.update(input_aliases=sorted(inputs), target_aliases=sorted(targets))
        return _register_requirements(result)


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
    _require(all(_refs(terms[k]) <= declared for k in ("grain_columns", "signal_columns", "outcome_columns"))
             and terms["grain_columns"] and terms["outcome_columns"],
             "An accepted outcome and grain must resolve to actual registered source columns.")
    accepted = set(terms["accepted_external_tables"])
    _require(not accepted & set(terms["rejected_external_tables"])
             and accepted <= {t for t, data in register.physical_sources.items() if data.external},
             "An accepted external source must be registered independently.")
    return DesignAgreement(decision, canonical_json(source_profile), canonical_json(source_register))


def agreement_block():
    """Registry entry for the decision options that a ModelDesignProposal implements."""
    return {"block_id": "decision_agreement", "allowed_setting_names": [
        *_CHOICES, "features", "baseline_feature", "feature_lag_days", "feature_available_by_origin"]}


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
    observed = {t for t, c in _lineage(register, selected) if register.physical_sources[t].external}
    active_sources = {t for t, source in recipe.sources.items() if not source.inventory_only}
    rejected = set(agreement.decision.terms["rejected_external_tables"])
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
