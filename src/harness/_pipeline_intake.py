"""Run the trusted profile, consultation and ontology intake stages."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

from ._artifact_io import json_bytes, read_artifact_bytes, sha256
from ._pipeline_partition import ReservedDataset, _csv_bytes, _parse_csv
from .broker import APITransport, AutoMessageBroker, BrokerError, PromptRelease, RoleArtifact, RoleScope
from .broker.capabilities import reserved_identifier
from .broker.context import _VALIDATION_REASONS, _validation_feedback
from .broker.injection_guard import validate_output
from .broker.transport import transport_retry_delay
from .contracts.common import canonical_sha256
from .contracts.consultation import _scope_keys, render_consultation_offer
from .model_lab import rows
from .model_lab.design_agreement import DesignAgreement, bind_customer_decision, prepare_design_agreement
from .model_lab.design_package import _normalize_agreement
from .model_lab.data_access import _read_source, build_asof_view
from .model_lab.onboard import _ensure_key, inspect_sources
from .service_ontology.bridge import CONVERSION_FAILED, OntologyConversionError, ontology_proposal_to_service_ontology
from .service_ontology.catalog import ServiceOntology
from .service_ontology.domain_research import lookup_literature, validate_domain_topic
from .service_ontology.enrichment import ApprovedLocalTable, _verified_asof_sources, enrich_ontology
from .service_ontology.linkml_store import save_linkml_ontology


@dataclass(frozen=True)
class IntakeConclusion:
    """A verified consultation that ends without a modeling package."""

    status: str
    handoff: dict
    unresolved: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntakeResult:
    agreement: dict
    ontology: ServiceOntology
    profile: dict
    primary_table: str
    enrichment_dir: Path
    operator_requests_path: Path
    approved_local_tables: tuple[ApprovedLocalTable, ...]
    base_entity: str | None
    required_sources: tuple[str, ...]
    require_full_coverage: bool


def _read_document(value):
    if isinstance(value, (str, Path)):
        return json.loads(read_artifact_bytes(Path(value)).decode("utf-8-sig"))
    return value


def _write_json(path: Path, value) -> None:
    path.write_bytes(json_bytes(value) + b"\n")


def _source_path(value, directory):
    if not isinstance(value, (str, Path)):
        raise ValueError("Source paths must identify local CSV files.")
    path = directory / value
    if (path.suffix.casefold() != ".csv" or reserved_identifier(path.name)
            or any(part.casefold() in {"holdout", "hold-out", "sealed", "reserved", "private", "evaluation"}
                   for part in path.parts[:-1])):
        raise ValueError("Source paths must identify development CSV files.")
    return path


def resolve_sources(*, data=None, sources=None, primary_table=None) -> tuple[dict[str, Path], str]:
    """Resolve local source paths and identify the modeling table without reading rows."""
    if (data is None) == (sources is None):
        raise ValueError("Supply exactly one of --data and --sources.")
    if data is not None:
        path = Path(data)
        candidate = path.stem
        name = primary_table or (candidate if rows.ROW_ID.fullmatch(candidate) and candidate != "model_input" else "data")
        sources = {name: path}
    directory = Path.cwd()
    if isinstance(sources, (str, Path)):
        directory = Path(sources).resolve().parent
        sources = _read_document(sources)
    if isinstance(sources, dict) and isinstance(sources.get("sources"), dict):
        declared = sources.get("primary_table")
        if primary_table is not None and declared not in (None, primary_table):
            raise ValueError("Conflicting primary tables.")
        primary_table = primary_table or declared
        sources = sources["sources"]
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 12:
        raise ValueError("Provide one to twelve named development CSV sources.")
    paths = {}
    for table_id, source in sources.items():
        if (not isinstance(table_id, str) or not rows.ROW_ID.fullmatch(table_id)
                or table_id == "model_input" or reserved_identifier(table_id)):
            raise ValueError("Invalid or reserved source table identifier.")
        path = _source_path(source, directory)
        if not path.is_file():
            raise ValueError(f"No local CSV found for source table {table_id}.")
        if any(path.samefile(other) for other in paths.values()):
            raise ValueError("Each registered table must refer to a distinct development CSV.")
        paths[table_id] = path
    if primary_table is None and len(paths) > 1:
        raise ValueError("A multi-table manifest requires an explicit primary table.")
    if primary_table is None:
        primary_table = next(iter(paths))
    if primary_table not in paths:
        raise ValueError("The primary table is not in the source manifest.")
    return paths, primary_table


def _prepared_agreement(value) -> dict:
    if isinstance(value, DesignAgreement):
        value = {
            **value.decision.evidence,
            "source_profile": value.profile,
            "source_register": json.loads(value.register_json),
        }
    value = _read_document(value)
    if not isinstance(value, dict) or not {"consultation_receipt", "transcript"} <= value.keys():
        raise ValueError("A prepared agreement requires its original consultation receipt and transcript.")
    decision = bind_customer_decision(value.get("handoff"), consultation_receipt=value["consultation_receipt"],
                                      transcript=value["transcript"])
    if decision.handoff.get("recommended_track") in {"rule_first", "blocked_needs_data"}:
        return decision.evidence
    _normalize_agreement(value)
    return json.loads(json_bytes({**value, "handoff": decision.handoff}))


def _call_record(envelope: dict, *, consultation_turn_id: str | None = None) -> dict:
    record = {"envelope": envelope, "envelope_sha256": canonical_sha256(envelope)}
    if consultation_turn_id is not None:
        record["consultation_turn_id"] = consultation_turn_id
    record["receipt_sha256"] = canonical_sha256(record)
    return record


def _broker(root: Path, transport: APITransport, audit_dir: Path, limit: int) -> AutoMessageBroker:
    release = PromptRelease.load(root / "prompts", model_config=transport.run_spec())
    attempts = 0

    def authorize(request):
        nonlocal attempts
        attempts += 1
        if attempts > limit:
            raise ValueError("The stage exhausted its broker call limit.")
        _write_json(audit_dir / f"{request.request_id}.json", {
            "actor": request.scope.actor,
            "prompt_release_id": request.prompt_release_id,
            "input_artifact_hashes": dict(request.input_artifact_hashes),
            "rendered_context_sha256": request.rendered_context_hash,
            "llm_attempt_id": request.llm_attempt_id,
        })

    def record(request, result):
        _write_json(audit_dir / f"{request.request_id}.result.json", {
            "status": result.status,
            "transport_status": result.status,
            "provider_request_id": result.provider_request_id,
            "actual_model": result.actual_model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        })

    audit_dir.mkdir()
    return AutoMessageBroker(release, transport, authorize_attempt=authorize, record_attempt_result=record,
                             require_decision_terms=True)


def _dispatch(broker, scope, artifacts, *, audit_dir, max_attempts, convert=None, **state):
    state = {
        "case_id": scope.case_id, "episode_id": scope.episode_id, "workflow_state": scope.stage, **state,
    }
    artifact_scope = "service" if broker.transport.live else "test_only"
    transport_failures = 0
    for attempt in range(1, max_attempts + 1):
        # Broker request identity pins the exact request, including any validation feedback.
        request = broker.prepare(scope, state, artifacts, artifact_scope=artifact_scope)
        result = broker.send(request)
        if result.status == "completed":
            transport_failures = 0
        try:
            envelope = broker.accept(request, result, current_state=state).envelope
            return envelope, convert(envelope) if convert is not None else None
        except BrokerError as error:
            if error.transport_status is not None:
                transport_failures += 1
                delay = transport_retry_delay(error.transport_status, transport_failures)
                if delay is None or attempt == max_attempts:
                    raise
                if delay:
                    sleep(delay)
                continue
            if error.code not in _VALIDATION_REASONS:
                raise
            feedback = _validation_feedback(error.code, error.reason, error.detail_code)
            validate_output(feedback, request.context.messages[0][1])
            result_path = audit_dir / f"{request.request_id}.result.json"
            _write_json(result_path, {**_read_document(result_path), "validation_error": feedback})
            if attempt == max_attempts:
                raise
            state["previous_validation_error"] = feedback


def _validate_consultation_source(agreement, customer_card, customer_client):
    if sum((agreement is not None, customer_card is not None, callable(customer_client))) != 1:
        raise ValueError("Supply exactly one of an agreement, customer_card or customer input callback.")
    if customer_card is not None and customer_client is None:
        raise ValueError("A customer card requires its own customer transport.")


_DECLINE = {"거절", "거절합니다"}


def _customer_reply(customer_input, turns, *, offer):
    prompt = turns[-1]["text"] if turns else (
        "최근 어떤 결정을 내리기 어려우셨나요? 자료로 알아내고 싶은 일과 그 결과로 바꿀 일을 편하게 말씀해 주세요."
    )
    if offer:
        prompt += ("\n이대로 진행하려면 ‘수락’, 처음 요청으로 돌아가려면 ‘원안 유지’, 그만두려면 ‘거절’을 입력해 주세요."
                   "\n바꾸고 싶은 조건이 있으면 그대로 적어 주세요. 수락 후에는 추가 질문 없이 진행합니다.")
    try:
        text = customer_input(prompt + "\n> ")
    except EOFError:
        raise ValueError("상담 입력이 끝나 합의 없이 중단했습니다.") from None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("상담 답변이 비어 있어 합의 없이 중단했습니다.")
    response = {"utterance": text}
    if offer:
        command = text.strip()
        if command in {"수락", "수락합니다", "동의", "동의합니다"}:
            choice = "accept"
        elif command == "원안 유지":
            choice = "keep_original"
        elif command in _DECLINE:
            choice = "decline"
        else:
            choice = "revise"
        response["scope_response"] = {"proposal_turn_id": turns[-1]["turn_id"], "choice": choice}
    return response


def _identity_register(decision, profile, local_tables) -> dict:
    """Bind accepted physical column roles without asserting unverified availability."""
    terms = decision.terms
    local_by_id = {table.table_id: table for table in local_tables}
    physical, tables = {}, {}
    for item in profile["tables"]:
        table_id = item["table_id"]
        columns = [column["name"] for column in item["columns"]]
        identity, inputs, outcomes = (
            [ref["column"] for ref in terms[role] if ref["table_id"] == table_id]
            for role in ("grain_columns", "signal_columns", "outcome_columns")
        )
        local = local_by_id.get(table_id)
        physical[table_id] = {
            "columns": columns,
            "source_url": None,
            "license": None,
            "external": local is not None,
            "availability": "versioned" if local else "unverified",
            "availability_column": (local.published_at_col or local.received_at_col) if local else None,
            "evidence": f"Approved local source snapshot SHA-256 {local.expected_sha256}." if local else None,
        }
        tables[table_id] = {
            "kind": "physical",
            "source_url": None,
            "license": None,
            "decision_time": terms["decision_time"],
            "roles": {
                "identity": identity,
                "origin": "origin" if "origin" in columns and "origin" not in outcomes else None,
                "available_on": "available_on" if "available_on" in columns and "available_on" not in outcomes else None,
                "target_on": "target_on" if "target_on" in columns and "target_on" not in outcomes else None,
                "inputs": [name for name in inputs if name not in outcomes],
                "outcomes": outcomes,
            },
            "lineage": {column: [{"table_id": table_id, "column": column}] for column in columns},
            "review_conditions": [],
        }
    return {"schema_version": "consultation-design-sources.v1", "source_profile_sha256": canonical_sha256(profile),
            "physical_sources": physical, "tables": tables}


def _run_consultation(*, card, profile_artifact, source_register, profile, directory, root, service_client,
                      customer_client, case_id, episode_id, max_consultation_turns, intake_max_attempts, local_tables):
    interactive = callable(customer_client)
    if not interactive and (not isinstance(card, dict) or not card):
        raise ValueError("Supply a nonempty customer-card JSON object.")
    if type(max_consultation_turns) is not int or not 1 <= max_consultation_turns <= 32:
        raise ValueError("Consultation call limit must be from 1 to 32.")
    service_attempts = directory / "service_attempts"
    customer_attempts = directory / "customer_attempts"
    call_limit = max_consultation_turns * intake_max_attempts
    adviser = _broker(root, service_client, service_attempts, call_limit)
    adviser_scope = RoleScope(case_id, episode_id, "consultation", "CONSULTING")
    turns, adviser_calls = [], []
    receipt = {"handoff_accepted": False, "calls": adviser_calls}
    if interactive:
        receipt["customer_source"] = "human"
        receipt["customer_turn_hashes"] = []
    else:
        customer = _broker(root, customer_client, customer_attempts, call_limit)
        customer_scope = RoleScope(case_id, episode_id, "customer_simulator", "CONSULTING")
        card_artifact = RoleArtifact.freeze("customer-card", "customer_card", case_id, episode_id,
                                           frozenset({"customer_simulator"}), card)
        receipt["customer_calls"] = []

    def transcript():
        return RoleArtifact.freeze("dialogue", "transcript", case_id, episode_id,
                                   frozenset({"customer_simulator", "consultation"}), {"turns": turns})

    def save_progress():
        receipt["transcript_prefix_sha256"] = canonical_sha256(turns)
        _write_json(directory / "transcript.json", turns)
        _write_json(directory / "consultation_receipt.json", receipt)

    offer = None
    for index in range(1, max_consultation_turns + 1):
        if interactive:
            response = _customer_reply(customer_client, turns, offer=offer is not None)
        else:
            customer_envelope, _ = _dispatch(
                customer, customer_scope, (card_artifact, transcript()), audit_dir=customer_attempts,
                max_attempts=intake_max_attempts, turn_count=len(turns),
                proposal_turn_id=turns[-1]["turn_id"] if offer is not None else None,
            )
            receipt["customer_calls"].append(_call_record(customer_envelope))
            response = customer_envelope["payload"]
        turn = {"turn_id": f"customer-{index}", "role": "customer", "text": response["utterance"],
                "received_at": datetime.now(UTC).isoformat()}
        if response.get("scope_response") is not None:
            turn["scope_response"] = response["scope_response"]
        if interactive:
            receipt["customer_turn_hashes"].append(canonical_sha256(turn))
        turns.append(turn)
        save_progress()
        choice = (response.get("scope_response") or {}).get("choice")
        if choice == "decline" or interactive and turn["text"].strip() in _DECLINE:
            if interactive:
                return IntakeConclusion("declined", {})
            raise ValueError("The customer declined the scope. No design agreement was issued.")
        if choice == "accept":
            adviser_envelope = adviser.finalize_consultation(adviser_scope, (transcript(), profile_artifact), offer)
        else:
            adviser_envelope, _ = _dispatch(
                adviser, adviser_scope, (transcript(), profile_artifact), audit_dir=service_attempts,
                max_attempts=intake_max_attempts, turn_count=len(turns), awaiting_offer=True,
            )
        action, payload = adviser_envelope["action"], adviser_envelope["payload"]
        turn_id = f"consultation-{len(adviser_calls) + 1}"
        adviser_calls.append(_call_record(adviser_envelope, consultation_turn_id=turn_id))
        if action == "submit_consultation_handoff":
            receipt["handoff_accepted"] = True
            decision = bind_customer_decision(payload, consultation_receipt=receipt, transcript=turns)
            save_progress()
            if decision.handoff.get("recommended_track") in {"rule_first", "blocked_needs_data"}:
                return decision.evidence
            decision.require_model()
            if source_register is None:
                source_register = _identity_register(decision, profile, local_tables)
            agreement = prepare_design_agreement(payload, consultation_receipt=receipt, transcript=turns,
                                                 source_profile=profile, source_register=source_register)
            return _prepared_agreement(agreement)
        offer = adviser_envelope if action == "propose_scope_adjustment" else None
        text = render_consultation_offer(payload) if offer is not None else "\n".join(payload["questions"])
        turns.append({"turn_id": turn_id, "role": "consultation", "text": text,
                      "received_at": datetime.now(UTC).isoformat()})
        save_progress()
    raise ValueError("The consultation reached its call limit without an accepted handoff.")


def _local_tables(value) -> tuple[ApprovedLocalTable, ...]:
    directory = Path(value).resolve().parent if isinstance(value, (str, Path)) else Path.cwd()
    entries = _read_document(value)
    if not isinstance(entries, (list, tuple)):
        raise ValueError("Approved local tables must be a JSON array.")
    tables = []
    for entry in entries:
        table = ApprovedLocalTable.model_validate(entry)
        path = _source_path(table.path, directory)
        tables.append(ApprovedLocalTable.model_validate({**table.model_dump(), "path": str(path)}))
    if len({table.table_id.casefold() for table in tables}) != len(tables):
        raise ValueError("Approved local tables must have distinct table identifiers.")
    return tuple(tables)


def _profile_development(source_paths, local_tables, primary_table) -> dict:
    profile = inspect_sources(source_paths, include_missing_rates=True)
    registered = {table["table_id"]: table for table in profile["tables"]}
    for approval in local_tables:
        table_id = approval.table_id
        if table_id == primary_table or reserved_identifier(table_id):
            raise ValueError("An approved local source requires a separate nonreserved table identifier.")
        if table_id in registered:
            table = registered[table_id]
        else:
            [table] = inspect_sources({table_id: Path(approval.path)})["tables"]
            profile["tables"].append(table)
        if table["sha256"] != approval.expected_sha256:
            raise ValueError(f"Approved local source {table_id} differs from its registered SHA-256.")
        allowed = set(approval.columns + approval.right_on) | {approval.right_effective_day_col}
        allowed.update(name for name in (approval.published_at_col, approval.received_at_col) if name)
        if not allowed <= {col["name"] for col in table["columns"]}:
            raise ValueError(f"Approved local source {table_id} is missing a registered column.")
        table["columns"] = [col for col in table["columns"] if col["name"] in allowed]
        table["external"] = True
        table["published_at_column"] = approval.published_at_col or approval.received_at_col
    return profile


def _verify_development_keys(ontology, source_paths, local_tables):
    """Check observed keys against the exact development snapshots used for profiling."""
    paths = {**source_paths, **{table.table_id: table.path for table in local_tables}}
    hashes = {table.table_id: table.sha256 for table in ontology.inventory}
    frames, entities = {}, {}
    for entity in ontology.entities:
        if entity.status != "materialized":
            continue
        # The proposal bridge binds each materialized entity to one physical table.
        table_ids = {ref.table_id for prop in entity.properties for ref in prop.sources}
        if len(table_ids) != 1 or not table_ids <= paths.keys():
            raise OntologyConversionError("Missing development table.", code="ontology_entity_key_invalid")
        table_id, = table_ids
        if table_id not in frames:
            frames[table_id], _ = _read_source(paths[table_id], table_id, (), preserve_text=True,
                                                expected_sha256=hashes[table_id])
        frame = frames[table_id]
        try:
            _ensure_key(frame[entity.key].replace(r"^\s+$", None, regex=True), entity.key, table_id)
        except ValueError as error:
            raise OntologyConversionError(str(error), code="ontology_entity_key_invalid") from None
        entities[entity.entity_id] = frame

    for link in ontology.relationships:
        if link.status != "validated":
            continue
        left = entities[link.from_entity][[key.from_property for key in link.keys]].dropna()
        right = entities[link.to_entity][[key.to_property for key in link.keys]].dropna()
        if ((link.cardinality in {"1:1", "1:N"} and left.duplicated().any())
                or (link.cardinality in {"1:1", "N:1"} and right.duplicated().any())
                or set(left.itertuples(index=False, name=None)).isdisjoint(right.itertuples(index=False, name=None))):
            raise OntologyConversionError("Declared join does not match the observed keys.",
                                          code="ontology_relationship_key_invalid")


def run_intake(*, source_paths, primary_table, output_dir, root, service_client, customer_client=None,
               agreement=None, customer_card=None, offline=False, ontology_options=None, source_register=None,
               max_consultation_turns=8, intake_max_attempts=4, case_id=None, episode_id=None,
               reserved_source_paths=()) -> IntakeResult | IntakeConclusion:
    """Use development-only source paths and issue an ontology from a receipt-backed agreement."""
    _validate_consultation_source(agreement, customer_card, customer_client)
    if service_client is None:
        raise ValueError("The ontology stage requires a service client.")
    if type(intake_max_attempts) is not int or intake_max_attempts < 1:
        raise ValueError("intake_max_attempts must be a positive integer.")
    output_dir, root = Path(output_dir), Path(root)
    profile_dir, consult_dir, ontology_dir = (output_dir / name
                                              for name in ("01_profile", "02_consultation", "03_ontology"))
    profile_dir.mkdir(exist_ok=True)
    consult_dir.mkdir(exist_ok=True)
    options = dict(ontology_options or {})
    domain_topic = options.pop("domain_topic", None)
    if domain_topic is not None:
        domain_topic = validate_domain_topic(domain_topic)
    local_tables = _local_tables(options.pop("approved_local_tables", ()))
    for table in local_tables:
        path = Path(table.path)
        if not path.is_file():
            raise ValueError(f"No approved local CSV found for {table.table_id}.")
        if any(path.samefile(other) for other in reserved_source_paths):
            raise ValueError("A modeling ledger cannot also be an external ASOF source.")
    base_entity = options.pop("base_entity", None)
    required_sources = tuple(options.pop("required_sources", ()))
    require_full_coverage = options.pop("require_full_coverage", False)
    approved_metadata = _read_document(options.pop("approved_source_metadata", None))
    consultation_clocks = None
    if approved_metadata is not None:
        if not isinstance(approved_metadata, dict):
            raise ValueError("Approved source metadata must be a JSON object.")
        approved_metadata = dict(approved_metadata)
        consultation_clocks = approved_metadata.pop("consultation_source_clocks", None)
    if consultation_clocks is not None:
        if (not isinstance(consultation_clocks, dict)
                or consultation_clocks.get("schema_version") != "consultation-source-clock-facts.v1"):
            raise ValueError("Registered publication evidence requires consultation-source-clock-facts.v1.")
        local_ids = {table.table_id for table in local_tables}
        for key in ("facts", "column_roles"):
            records = consultation_clocks.get(key, [])
            if not isinstance(records, list) or any(
                not isinstance(record, dict) or not isinstance(record.get("table_id"), str)
                or record["table_id"] not in local_ids for record in records
            ):
                raise ValueError("Registered publication evidence must match approved local table IDs.")
    service_id = options.pop("service_id", None)
    service_name = options.pop("service_name", None)
    scope = options.pop("scope", None)
    card = _read_document(customer_card)
    case_id = case_id or (card.get("case_id") if isinstance(card, dict) else None) or primary_table
    episode_id = episode_id or (card.get("episode_id") if isinstance(card, dict) else None) or "pipeline"

    profile = _profile_development(source_paths, local_tables, primary_table)
    _write_json(profile_dir / "source_profile.json", profile)
    profile_artifact = RoleArtifact.freeze("data-profile", "data_profile", case_id, episode_id,
                                          frozenset({"consultation", "ontology"}), profile)
    if agreement is None:
        consultation_profile = profile_artifact
        if consultation_clocks is not None:
            consultation_profile = RoleArtifact.freeze(
                "data-profile", "data_profile", case_id, episode_id, frozenset({"consultation"}), profile,
                verified_source_metadata=consultation_clocks,
            )
        agreement = _run_consultation(card=card, profile_artifact=consultation_profile,
                                      source_register=_read_document(source_register), profile=profile,
                                      directory=consult_dir, root=root, service_client=service_client,
                                      customer_client=customer_client, case_id=case_id, episode_id=episode_id,
                                      max_consultation_turns=max_consultation_turns, intake_max_attempts=intake_max_attempts,
                                      local_tables=local_tables)
        if isinstance(agreement, IntakeConclusion):
            return agreement
    else:
        agreement = _prepared_agreement(agreement)
        _write_json(consult_dir / "transcript.json", agreement["transcript"])
        _write_json(consult_dir / "consultation_receipt.json", agreement["consultation_receipt"])
    _write_json(consult_dir / "design_agreement.json", agreement)
    decision = bind_customer_decision(agreement.get("handoff"), consultation_receipt=agreement["consultation_receipt"],
                                      transcript=agreement["transcript"])
    track = decision.handoff.get("recommended_track")
    if track in {"rule_first", "blocked_needs_data"}:
        return IntakeConclusion(track, decision.handoff)
    ontology_dir.mkdir(exist_ok=True)
    handoff = RoleArtifact.freeze("consultation-handoff", "consultation_handoff", case_id, episode_id,
                                 frozenset({"ontology"}), decision.handoff)
    metadata = ()
    if approved_metadata:
        metadata = (RoleArtifact.freeze("approved-source-metadata", "approved_source_metadata", case_id, episode_id,
                                        frozenset({"ontology"}), approved_metadata),)
    approved = decision.terms.get("approved_public_sources") or ()
    literature = ()
    if domain_topic:
        report = lookup_literature(domain_topic, approved=approved, agreement=agreement, offline=offline, options=options)
        _write_json(ontology_dir / "domain_literature.json", report)
        if report["papers"]:
            literature = (RoleArtifact.freeze("domain-literature", "domain_literature", case_id, episode_id,
                                              frozenset({"ontology"}), {"papers": report["papers"]}),)
    service_attempts = ontology_dir / "service_attempts"
    broker = _broker(root, service_client, service_attempts, intake_max_attempts)
    ontology_scope = RoleScope(case_id, episode_id, "ontology", "ONTOLOGY_BUILDING")

    def convert(envelope):
        if envelope["action"] == "request_clarification":
            return None
        try:
            catalog = ontology_proposal_to_service_ontology(
                envelope, profile_artifact, metadata or None, service_id=service_id or primary_table,
                service_name=service_name, scope=scope, design_agreement=agreement,
            )
            _verify_development_keys(catalog, source_paths, local_tables)
            return catalog
        except OntologyConversionError as error:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason=error.code) from None
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason=CONVERSION_FAILED) from None

    envelope, initial = _dispatch(
        broker, ontology_scope, (handoff, profile_artifact, *metadata, *literature), audit_dir=service_attempts,
        max_attempts=intake_max_attempts, convert=convert,
    )
    _write_json(ontology_dir / "ontology_receipt.json", _call_record(envelope))
    if envelope["action"] == "request_clarification":
        # The accepted consultation is closed. Neither ask again nor invent missing consent.
        return IntakeConclusion("blocked_needs_data", decision.handoff, tuple(envelope["payload"]["open_questions"]))
    _write_json(ontology_dir / "initial_ontology.json", initial.model_dump(mode="json"))
    ontology = enrich_ontology(
        initial, ontology_dir, design_agreement=agreement, offline=offline,
        approved_public_sources=approved, **options,
    )
    save_linkml_ontology(ontology, ontology_dir / "service_ontology.yaml")
    return IntakeResult(agreement, ontology, profile, primary_table, ontology_dir,
                        ontology_dir / "operator_data_requests.json", local_tables, base_entity, required_sources,
                        require_full_coverage)


def _attachment_sources(intake, approved_inputs, decision):
    accepted = _scope_keys(decision.terms["accepted_external_tables"])
    approved_signals = {(term["table_id"], term["column"]) for term in decision.terms["signal_columns"]}
    aliases = {}
    public_tables = set()
    references = {ref.reference_id: ref for ref in intake.ontology.external_references}
    for table in intake.ontology.inventory:
        ref = references.get(table.external_reference_id)
        if ref is not None and ref.status == "joined":
            aliases[table.table_id] = _scope_keys(value for value in (
                table.table_id, table.source_url, ref.name, ref.reference_id, ref.connector, ref.url,
                *ref.source_identifiers,
            ) if value)
            if ref.connector and ref.provenance_sha256 and table.status == "profiled":
                public_tables.add(table.table_id)
    local_tables = []
    for table in intake.approved_local_tables:
        table_aliases = aliases.setdefault(table.table_id, set())
        table_aliases.update(_scope_keys((table.table_id, *table.source_identifiers)))
        if accepted & table_aliases:
            local_tables.append(table)
    sources, _, _ = _verified_asof_sources(
        intake.ontology, intake.enrichment_dir.resolve(), intake.base_entity, local_tables,
        design_agreement=intake.agreement, skip_rejected_public=True,
    )
    selected = []
    for source in sources:
        table_aliases = aliases.get(source.table_id, set())
        auto_public = not source.track_versions and source.table_id in public_tables
        if not auto_public and not (accepted & table_aliases):
            continue
        columns = tuple(name for name in source.columns if name in approved_inputs
                        and (auto_public or (source.table_id, name) in approved_signals))
        if columns:
            selected.append(replace(source, columns=columns,
                                    text_columns=tuple(name for name in source.text_columns if name in columns)))
    attached = set().union(*(aliases[source.table_id] for source in selected))
    if missing := sorted(name for name in intake.required_sources if not (_scope_keys((name,)) & attached)):
        raise ValueError(f"Required external sources could not be attached: {', '.join(missing)}.")
    return selected


def _assemble_attachment(payload, sources, *, origin_column, base_table, outcome_columns, require_full_coverage):
    header, rows = _parse_csv(payload)
    join_keys = {origin_column}
    selected = []
    for source in sources:
        join_keys.update(source.left_on)
        if source.effective_on is not None:
            join_keys.add(source.effective_on[0])
        selected.extend(source.columns)
    if not join_keys <= set(header) or join_keys.intersection(outcome_columns):
        raise ValueError("The ASOF join needs registered base keys and a decision clock independent of outcomes.")
    if len(selected) != len(set(selected)) or set(selected).intersection(header):
        raise ValueError("Approved external inputs must have distinct names outside the base CSV schema.")
    key_positions = [index for index, name in enumerate(header) if name in join_keys]
    key_header = [header[index] for index in key_positions]
    key_rows = [[row[index] for index in key_positions] for row in rows]
    with TemporaryDirectory(prefix="pipeline-asof-") as temp:
        keys = Path(temp) / "keys.csv"
        keys.write_bytes(_csv_bytes(key_header, key_rows))
        view = build_asof_view(keys, sources, origin_col=origin_column, base_table_id=base_table,
                               preserve_base_text=True)
    if len(view.frame) != len(rows):
        raise ValueError("The ASOF result changed the number of base rows.")
    if require_full_coverage and any(item["unmatched_rows"] for item in view.join_lineage):
        raise ValueError("An approved source lacks full point-in-time coverage.")
    if any(item["future_leakage_rows"] for item in view.join_lineage):
        raise ValueError("An ASOF attachment used a publication after the decision time.")
    output_columns = [lineage["output_columns"][name]
                      for source, lineage in zip(sources, view.join_lineage, strict=True) for name in source.columns]
    output = view.frame.loc[:, output_columns]
    output.columns = selected
    numeric_csv = output.to_csv(index=False).encode("utf-8")
    enrich_header, enrich_rows = _parse_csv(numeric_csv)
    data = _csv_bytes(header + enrich_header, [row + fields for row, fields in zip(rows, enrich_rows, strict=True)])
    receipt = {
        "schema_version": "pipeline-asof-attachment.v1",
        "base_sha256": sha256(payload),
        "features_sha256": sha256(numeric_csv),
        "modeling_csv_sha256": sha256(data),
        "row_count": len(rows),
        "source_hashes": {source.table_id: view.source_hashes[source.table_id] for source in sources},
        "origin_column": origin_column,
        "approved_inputs": enrich_header,
        "join_lineage": view.join_lineage,
    }
    return data, numeric_csv, receipt


def attach_modeling_tables(intake: IntakeResult, partition: ReservedDataset, *, output_dir, outcome_bindings,
                           origin_column=None, approved_inputs=None) -> ReservedDataset:
    """Attach approved as-of columns independently to development and private ledgers."""
    if approved_inputs is None:
        raise ValueError("ASOF attachment requires the design package's approved inputs.")
    decision = bind_customer_decision(intake.agreement.get("handoff"),
                                      consultation_receipt=intake.agreement["consultation_receipt"],
                                      transcript=intake.agreement["transcript"])
    approved_outcomes = {(ref["table_id"], ref["column"]) for ref in decision.terms["outcome_columns"]}
    development = read_artifact_bytes(partition.development_path)
    if sha256(development) != partition.metadata["development_sha256"]:
        raise ValueError("A modeling ledger changed after partitioning.")
    with io.TextIOWrapper(io.BytesIO(development), encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
    outcomes = {name: {"table_id": intake.primary_table, "column": name} for name in header
                if (intake.primary_table, name) in outcome_bindings.get(name, ())
                and (intake.primary_table, name) in approved_outcomes}
    if not outcomes:
        raise ValueError("The modeling CSV has no agreed outcome with exact physical lineage in the primary table.")
    partition = replace(partition, metadata={**partition.metadata, "outcome_sources": outcomes})
    sources = _attachment_sources(intake, set(approved_inputs), decision)
    if not sources:
        return partition
    origin_column = origin_column or partition.time_column
    if origin_column is None:
        raise ValueError("Approved as-of sources require a registered decision timestamp.")
    for source in sources:
        if any(Path(source.path).samefile(path) for path in (partition.development_path, partition.holdout_path)):
            raise ValueError("A partitioned ledger cannot also be an external ASOF source.")
    holdout = read_artifact_bytes(partition.holdout_path)
    if sha256(holdout) != partition.holdout_sha256:
        raise ValueError("A modeling ledger changed after partitioning.")
    options = {"origin_column": origin_column, "base_table": intake.primary_table,
               "outcome_columns": set(outcome_bindings), "require_full_coverage": intake.require_full_coverage}
    development, features, receipt = _assemble_attachment(development, sources, **options)
    holdout, _, private_receipt = _assemble_attachment(holdout, sources, **options)
    if receipt["source_hashes"] != private_receipt["source_hashes"]:
        raise ValueError("Sources changed between the development and private joins.")
    receipt["ontology_sha256"] = intake.ontology.digest()
    private_receipt["ontology_sha256"] = receipt["ontology_sha256"]
    output_dir = Path(output_dir)
    development_path = output_dir / "development_enriched.csv"
    holdout_path = partition.holdout_path.with_name("holdout_enriched.csv")
    receipt_path = output_dir / "asof_receipt.json"
    files = (
        (holdout_path, holdout),
        (holdout_path.with_name("holdout_asof_receipt.json"), json_bytes(private_receipt) + b"\n"),
        (development_path, development),
        (output_dir / "enriched_features.csv", features),
        (receipt_path, json_bytes(receipt) + b"\n"),
    )
    created = []
    try:
        for path, data in files:
            with path.open("xb") as stream:
                created.append(path)
                stream.write(data)
    except OSError:
        for path in created:
            path.unlink()
        raise
    return replace(partition, development_path=development_path, holdout_path=holdout_path,
                   holdout_sha256=private_receipt["modeling_csv_sha256"],
                   metadata={**partition.metadata, "development_sha256": receipt["modeling_csv_sha256"],
                             "holdout_identity_sha256": partition.holdout_sha256,
                             "holdout_sha256": private_receipt["modeling_csv_sha256"],
                             "asof_receipt": str(receipt_path)})
