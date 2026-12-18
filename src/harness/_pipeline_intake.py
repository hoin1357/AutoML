"""Run the trusted profile, consultation and ontology intake stages."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from time import sleep

from ._artifact_io import json_bytes, read_artifact_bytes, require_plain
from ._pipeline_partition import ReservedDataset, _csv_bytes
from ._pipeline_split_scope import dated_input_constraints
from .broker import APITransport, AutoMessageBroker, BrokerError, PromptRelease, RoleArtifact, RoleScope
from .broker.capabilities import _column_name, reserved_identifier
from .broker.column_eligibility import LABEL_COLUMN
from .broker.consultation_intent import stop_command
from .broker.context import _VALIDATION_REASONS, _validation_feedback
from .broker.injection_guard import validate_output
from .broker.transport import transport_retry_delay
from .contracts.common import canonical_sha256
from .contracts.consultation import _scope_keys, explicit_acceptance, render_consultation_offer
from .model_lab import rows
from .model_lab.design_agreement import DesignAgreement, prepare_design_agreement
from .studio_rule_consent import bind_studio_customer_decision
from .model_lab.design_package import OntologyProposalConflict, _compile_package_fields, _normalize_agreement
from .model_lab.data_access import _read_source, build_asof_view
from .model_lab.onboard import _ensure_key, inspect_sources
from .service_ontology.bridge import CONVERSION_FAILED, OntologyConversionError, _catalog_id, ontology_proposal_to_service_ontology
from .service_ontology.catalog import ServiceOntology
from .service_ontology.domain_research import choose_public_topic, lookup_literature, validate_domain_topic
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
    deployment_conditions: tuple[str, ...] = ()


def _blocking_conditions(ontology, terms):
    # Only conditions on the agreed action (or its output) can stop research.
    action = terms["action"].casefold().strip()
    matches = [a for a in ontology.actions
               if action in {a.action_id.casefold(), a.description.casefold().strip()}]
    if not matches:
        targets = {item["column"] for item in terms["outcome_columns"]}
        matches = [a for a in ontology.actions if targets.intersection(a.required_properties)] or ontology.actions
    ids = {a.action_id for a in matches}
    blocked = {gap for a in matches for gap in a.blocked_by_gaps}
    return tuple(gap.description for gap in ontology.gaps
                 if gap.gap_id in blocked or ids.intersection(gap.blocks_tasks))


def _read_document(value):
    if isinstance(value, (str, Path)):
        return json.loads(read_artifact_bytes(Path(value)).decode("utf-8-sig"))
    return value


def _write_json(path: Path, value) -> None:
    path.write_bytes(json_bytes(value) + b"\n")


def _source_path(value, directory, *, allow_parquet=False):
    if not isinstance(value, (str, Path)):
        raise ValueError("Source paths must identify local CSV files.")
    path = directory / value
    extensions = (".csv", ".parquet") if allow_parquet else (".csv",)
    if (path.suffix.casefold() not in extensions or reserved_identifier(path.name)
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
        path = _source_path(source, directory, allow_parquet=data is not None)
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
    decision = bind_studio_customer_decision(value.get("handoff"), consultation_receipt=value["consultation_receipt"],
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


def _intake_rules_digest():
    """Pin the active validators separately from archived prompt text and schemas."""
    source = Path(__file__).resolve().parent
    paths = ("_llm_json.py", "broker/service.py", "broker/context.py", "broker/capabilities.py",
             "broker/column_eligibility.py", "broker/dto.py", "broker/consultation_intent.py", "broker/ontology_validation.py",
             "broker/injection_guard.py", "contracts/consultation.py", "service_ontology/bridge.py", "studio_rule_consent.py")
    return canonical_sha256({p: hashlib.sha256((source / p).read_bytes()).hexdigest() for p in paths})


def _broker(root: Path, transport: APITransport, audit_dir: Path, limit: int | None) -> AutoMessageBroker:
    release = PromptRelease.load(root / "prompts", model_config=transport.run_spec())
    rules_digest = _intake_rules_digest()
    attempts = 0

    def authorize(request):
        nonlocal attempts
        attempts += 1
        if limit is not None and attempts > limit:
            raise ValueError("The stage exhausted its broker call limit.")
        _write_json(audit_dir / f"{request.request_id}.json", {
            "actor": request.scope.actor,
            "prompt_release_id": request.prompt_release_id,
            "intake_rules_sha256": rules_digest,
            "response_schema_sha256": hashlib.sha256(request.context.schema_json.encode("utf-8")).hexdigest(),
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
                    getattr(broker.transport, "wait_before_retry", sleep)(delay)
                continue
            if error.code not in _VALIDATION_REASONS:
                raise
            feedback = _validation_feedback(error.code, error.reason, error.detail_code)
            validate_output(feedback, request.context.messages[0][1])
            result_path = audit_dir / f"{request.request_id}.result.json"
            _write_json(result_path, {**_read_document(result_path), "validation_error": feedback})
            if attempt == max_attempts:
                raise
            # Consultation recovery also applies to simulated customers, who
            # do not send a Studio public-research permission flag.
            if state.get("awaiting_offer") or "public_research" in state:
                state["repeated_validation_error"] = state.get("previous_validation_error") == feedback
            state["previous_validation_error"] = feedback


def _validate_consultation_source(agreement, customer_card, customer_client):
    if sum((agreement is not None, customer_card is not None, callable(customer_client))) != 1:
        raise ValueError("Supply exactly one of an agreement, customer_card or customer input callback.")
    if customer_card is not None and customer_client is None:
        raise ValueError("A customer card requires its own customer transport.")


_DECLINE = {"거절", "거절합니다"}


def _customer_reply(customer_input, turns, *, offer, semantic_consultation=False):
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
        if explicit_acceptance(command):
            choice = "accept"
        elif command == "원안 유지":
            choice = "keep_original"
        elif command in _DECLINE or (semantic_consultation and stop_command(command)):
            choice = "decline"
        else:
            choice = "revise"
        response["scope_response"] = {"proposal_turn_id": turns[-1]["turn_id"], "choice": choice}
    return response


def _identity_register(decision, profile, local_tables, source_clocks=None) -> dict:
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
        clocks = (source_clocks or {}).get(table_id, {})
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
                **{role: clocks.get(role) for role in ("origin", "available_on", "target_on")},
                "inputs": [name for name in inputs if name not in outcomes],
                "outcomes": outcomes,
            },
            "lineage": {column: [{"table_id": table_id, "column": column}] for column in columns},
            "review_conditions": [],
        }
    return {"schema_version": "consultation-design-sources.v1", "source_profile_sha256": canonical_sha256(profile),
            "physical_sources": physical, "tables": tables}


def _run_consultation(*, card, profile_artifact, source_register, profile, directory, root, service_client,
                      customer_client, case_id, episode_id, max_consultation_turns, intake_max_attempts, local_tables,
                      public_research=None, source_clocks=None, omitted_column_count=0, split_constraints=None):
    interactive = callable(customer_client)
    semantic = interactive and bool(getattr(service_client, "semantic_consultation", False))
    if not interactive and (not isinstance(card, dict) or not card):
        raise ValueError("Supply a nonempty customer-card JSON object.")
    if max_consultation_turns is None and interactive:
        # Every new turn requires a human reply. _dispatch still bounds automatic retries.
        indices, call_limit = count(1), None
    elif type(max_consultation_turns) is int and 1 <= max_consultation_turns <= 32:
        indices = range(1, max_consultation_turns + 1)
        call_limit = max_consultation_turns * intake_max_attempts
    else:
        raise ValueError("Consultation call limit must be from 1 to 32.")
    service_attempts = directory / "service_attempts"
    customer_attempts = directory / "customer_attempts"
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
    # A completed interview must keep the actual acceptance, never replay
    # an inferred choice or call the customer again.
    resume_at = 0
    if interactive and (prior := getattr(service_client, "consultation_prefix", None)):
        if canonical_sha256(profile) != prior["profile_sha256"]:
            raise ValueError("Cannot resume a consultation with a different data profile.")
        if "agreement" in prior:
            original = _prepared_agreement(prior["agreement"])
            if (original.get("source_profile") != profile or "prior_ontology" not in prior
                    or original["consultation_receipt"].get("customer_source") != "human"):
                raise ValueError("The approved study does not match these inputs.")
            _write_json(directory / "transcript.json", original["transcript"])
            _write_json(directory / "consultation_receipt.json", original["consultation_receipt"])
            return original
        turns.extend(prior["turns"])
        adviser_calls.extend(prior["calls"])
        receipt["customer_turn_hashes"] = [canonical_sha256(turn) for turn in turns[::2]]
        resume_at = len(adviser_calls) + 1
        save_progress()
    for index in indices:
        if index < resume_at:
            continue
        if index == resume_at:
            turn = turns[-1]
        else:
            if interactive:
                response = _customer_reply(customer_client, turns, offer=offer is not None,
                                           semantic_consultation=semantic)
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
        choice = (turn.get("scope_response") or {}).get("choice")
        if (choice == "decline" or interactive and
                (turn["text"].strip() in _DECLINE or (semantic and stop_command(turn["text"])))):
            if interactive:
                return IntakeConclusion("declined", {})
            raise ValueError("The customer declined the scope. No design agreement was issued.")
        if choice == "accept":
            adviser_envelope = adviser.finalize_consultation(adviser_scope, (transcript(), profile_artifact), offer)
        else:
            inputs = (transcript(), profile_artifact)
            # A one-time Studio hint is neither customer testimony nor a data source.
            if index == 1:
                hint = dict(getattr(service_client, "consultation_hint", None) or {}) if interactive else {}
                if omitted_column_count:
                    hint["omitted_column_count"] = omitted_column_count
                if split_constraints:
                    hint["evaluation_constraints"] = split_constraints
                if hint:
                    inputs += (RoleArtifact.freeze("ontology-hint", "ontology_hint", case_id, episode_id,
                                                   frozenset({"consultation"}), hint),)
            adviser_envelope, _ = _dispatch(
                adviser, adviser_scope, inputs, audit_dir=service_attempts,
                max_attempts=intake_max_attempts, turn_count=len(turns), awaiting_offer=True,
                **({"public_research": public_research} if public_research is not None else {}),
                **({"semantic_consultation": True} if semantic else {}),
            )
        action, payload = adviser_envelope["action"], adviser_envelope["payload"]
        turn_id = f"consultation-{len(adviser_calls) + 1}"
        adviser_calls.append(_call_record(adviser_envelope, consultation_turn_id=turn_id))
        if action == "end_consultation":
            save_progress()
            return IntakeConclusion("declined", {})
        if action == "submit_consultation_handoff":
            receipt["handoff_accepted"] = True
            decision = bind_studio_customer_decision(payload, consultation_receipt=receipt, transcript=turns)
            save_progress()
            if decision.handoff.get("recommended_track") in {"rule_first", "blocked_needs_data"}:
                return decision.evidence
            decision.require_model()
            if source_register is None:
                source_register = _identity_register(decision, profile, local_tables, source_clocks)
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


def _profile_development(source_paths, local_tables, primary_table, *, stream=False) -> dict:
    profile = inspect_sources(source_paths, include_missing_rates=True, stream=stream)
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


def _role_visible_source_profile(profile):
    """Project host-profiled physical headers without renaming or weakening the broker."""
    visible, omitted = [], set()
    for table in profile["tables"]:
        columns = []
        for field in table["columns"]:
            name = field["name"]
            if not isinstance(name, str):
                # A broken profile is different from a real, unshareable physical header.
                raise ValueError("A physical source profile needs string column names.")
            try:
                _column_name(name)
            except ValueError:
                omitted.add((table["table_id"], name))
            else:
                columns.append(field)
        visible.append({**table, "columns": columns})
    return {**profile, "tables": visible}, omitted


def _require_role_column_visibility(omitted, required):
    if omitted.intersection(required):
        raise BrokerError("LLM_INPUT_INVALID", reason="required_role_column_omitted")


def _key_frame(path, expected, columns):
    """Project only the requested keys from the exact CSV snapshot profiled earlier."""
    import pandas as pd

    require_plain(path)
    digest = hashlib.sha256()
    with SpooledTemporaryFile(max_size=8_000_000, dir=path.parent) as snapshot:
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                snapshot.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("The development table changed after profiling.")
        snapshot.seek(0)
        return pd.read_csv(snapshot, encoding="utf-8-sig", usecols=sorted(columns), dtype="string",
                           keep_default_na=False, na_values=[""], skip_blank_lines=False)


def _development_calendar(frame, keys, column):
    """Count observed key pairs within each series, without expanding a calendar grid."""
    import numpy as np

    dates = frame[column]
    result = {"column": column, "first_date": str(dates.min()), "last_date": str(dates.max()),
              "distinct_dates": int(dates.nunique())}
    # Profiled dates are canonical ISO days. Place each series on a separate stretch
    # of the number line so neither gaps nor seven-day matches cross series.
    days = dates.to_numpy(dtype="datetime64[D]").astype("int64")
    span = int(days.max() - days.min())
    other_keys = [name for name in keys if name != column]
    if other_keys:
        groups = frame.groupby(other_keys, sort=False).ngroup()
        days += groups.to_numpy(dtype="int64") * (2 * span + 8)
    days.sort()
    steps = np.diff(days)
    steps = steps[steps <= span]
    if steps.size and np.median(steps) == 1:
        result["within_series_calendar_gaps"] = int(steps.sum()) - len(steps)
        result["rows_with_same_key_7_days_earlier"] = int(np.isin(days - 7, days, assume_unique=True).sum())
    return result


def _development_check(frame, table, keys, outcome_columns, unique):
    columns = {field["name"]: field for field in table["columns"]}
    check = {"table_id": table["table_id"], "rows": len(frame), "key_columns": keys,
             "unique_non_null_key": unique, "outcomes": []}
    for ref in outcome_columns:
        if ref["table_id"] != table["table_id"]:
            continue
        # Use only exact full-profile counts, never extrapolate from a sample.
        rate = columns.get(ref["column"], {}).get("missing_rate")
        if rate is not None and len(frame) and 0 <= rate <= 1:
            missing = round(rate * len(frame))
            if missing / len(frame) == rate:
                check["outcomes"].append({"column": ref["column"], "missing": missing,
                                          "non_missing": len(frame) - missing})
    date_keys = [name for name in keys if columns.get(name, {}).get("data_type") == "date"]
    if unique and len(date_keys) == 1 and len(frame):
        check["calendar"] = _development_calendar(frame, keys, date_keys[0])
    return check


def _check_agreed_grain(profile, primary_table, path, terms):
    """A request for clarification may have no entity yet. Check only the signed grain."""
    grain = terms["grain_columns"]
    if not grain or any(ref["table_id"] != primary_table for ref in grain):
        return {"tables": []}
    table = next(t for t in profile["tables"] if t["table_id"] == primary_table)
    keys = [ref["column"] for ref in grain]
    frame = _key_frame(path, table["sha256"], keys)
    if len(frame) != table["rows"]:
        raise ValueError("Development row count differs from the profiled source.")
    try:
        _ensure_key(frame.replace(r"^\s+$", None, regex=True), keys, primary_table)
        unique = True
    except ValueError:
        unique = False
    return {"tables": [_development_check(frame, table, keys, terms["outcome_columns"], unique)]}


def _verify_development_keys(ontology, source_paths, local_tables, *, stream_table=None,
                             profile=None, outcome_columns=()):
    """Check observed keys against the exact development snapshots used for profiling."""
    paths = {**source_paths, **{table.table_id: table.path for table in local_tables}}
    hashes = {table.table_id: table.sha256 for table in ontology.inventory}
    frames, entities = {}, {}
    profiles = {table["table_id"]: table for table in profile["tables"]} if profile else {}
    verified = []
    if stream_table is not None:
        keys = {entity.entity_id: set(entity.key) for entity in ontology.entities if entity.status == "materialized"
                and any(ref.table_id == stream_table for prop in entity.properties for ref in prop.sources)}
        for link in ontology.relationships:
            if link.status == "validated":
                if link.from_entity in keys:
                    keys[link.from_entity].update(key.from_property for key in link.keys)
                if link.to_entity in keys:
                    keys[link.to_entity].update(key.to_property for key in link.keys)
        if keys:
            frames[stream_table] = _key_frame(paths[stream_table], hashes[stream_table], set.union(*keys.values()))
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
        table = profiles.get(table_id)
        if not table or table.get("sha256") != hashes[table_id] or table.get("rows") != len(frame):
            continue
        verified.append(_development_check(frame, table, entity.key, outcome_columns, True))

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
    return {"tables": verified}


def run_intake(*, source_paths, primary_table, output_dir, root, service_client, customer_client=None,
               agreement=None, customer_card=None, offline=False, ontology_options=None, source_register=None,
               max_consultation_turns=8, intake_max_attempts=4, case_id=None, episode_id=None,
               reserved_source_paths=(), has_decision_clock=True, source_clocks=None,
               required_source_columns=(), derived_source_columns=(), dated_candidate_columns=(),
               registered_split_mode=None) -> IntakeResult | IntakeConclusion:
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
    public_research = options.pop("public_research", False if callable(customer_client) else None)
    if public_research is not None or callable(customer_client):
        if type(public_research) is not bool or not callable(customer_client):
            raise ValueError("Public research permission must be a boolean from an interactive customer.")
        public_research = public_research and not offline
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

    # The partitioner has already replaced the primary input with development-only CSV.
    stream = bool(reserved_source_paths and reserved_source_paths[0].suffix.casefold() == ".parquet")
    profile = _profile_development(source_paths, local_tables, primary_table, stream=stream)
    _write_json(profile_dir / "source_profile.json", profile)
    role_profile, omitted_columns = _role_visible_source_profile(profile)
    if omitted_columns:
        _write_json(profile_dir / "role_column_visibility.json",
                    {"schema_version": "role-column-visibility.v1", "omitted_column_count": len(omitted_columns)})
        _require_role_column_visibility(omitted_columns, ((primary_table, name) for name in required_source_columns))
        if not any(
                col["name"] not in derived_source_columns and not reserved_identifier(LABEL_COLUMN.sub("_", col["name"]))
                for table in role_profile["tables"] if table["table_id"] == primary_table for col in table["columns"]):
            raise BrokerError("LLM_INPUT_INVALID", reason="no_role_visible_columns")
    profile_artifact = RoleArtifact.freeze("data-profile", "data_profile", case_id, episode_id,
                                          frozenset({"consultation", "ontology"}), role_profile)
    if agreement is None:
        consultation_profile = profile_artifact
        if consultation_clocks is not None:
            consultation_profile = RoleArtifact.freeze(
                "data-profile", "data_profile", case_id, episode_id, frozenset({"consultation"}), role_profile,
                verified_source_metadata=consultation_clocks,
            )
        agreement = _run_consultation(card=card, profile_artifact=consultation_profile,
                                      source_register=_read_document(source_register), profile=profile,
                                      directory=consult_dir, root=root, service_client=service_client,
                                      customer_client=customer_client, case_id=case_id, episode_id=episode_id,
                                      max_consultation_turns=max_consultation_turns, intake_max_attempts=intake_max_attempts,
                                      local_tables=local_tables, public_research=public_research, source_clocks=source_clocks,
                                      omitted_column_count=len(omitted_columns),
                                      split_constraints=dated_input_constraints(
                                          dated_candidate_columns, registered_mode=registered_split_mode))
        if isinstance(agreement, IntakeConclusion):
            return agreement
    else:
        agreement = _prepared_agreement(agreement)
        _write_json(consult_dir / "transcript.json", agreement["transcript"])
        _write_json(consult_dir / "consultation_receipt.json", agreement["consultation_receipt"])
    decision = bind_studio_customer_decision(agreement.get("handoff"), consultation_receipt=agreement["consultation_receipt"],
                                      transcript=agreement["transcript"])
    _require_role_column_visibility(omitted_columns, (
        (ref["table_id"], ref["column"])
        for field in ("grain_columns", "signal_columns", "outcome_columns", "alternative_outcomes")
        for ref in decision.terms.get(field) or ()
    ))
    _write_json(consult_dir / "design_agreement.json", agreement)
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
    # Only a human opt-in AND a signed, accepted scope can trigger automatic discovery.
    if public_research is False:
        approved = ()
    elif public_research and "crossref" in approved and not domain_topic:
        domain_topic = choose_public_topic(service_client, decision.handoff)
    literature = ()
    report = None
    if domain_topic:
        report = lookup_literature(domain_topic, approved=approved, agreement=agreement, offline=offline, options=options)
        _write_json(ontology_dir / "domain_literature.json", report)
        if report["papers"]:
            literature = (RoleArtifact.freeze("domain-literature", "domain_literature", case_id, episode_id,
                                              frozenset({"ontology"}), {"papers": report["papers"]}),)
    service_attempts = ontology_dir / "service_attempts"
    human = agreement["consultation_receipt"].get("customer_source") == "human"
    # A second, evidence-based decision is distinct from retries of malformed proposals.
    broker = _broker(root, service_client, service_attempts, intake_max_attempts * (2 if human else 1))
    ontology_scope = RoleScope(case_id, episode_id, "ontology", "ONTOLOGY_BUILDING")
    checks = {}

    def convert(envelope):
        if envelope["action"] == "request_clarification":
            return None
        try:
            catalog = ontology_proposal_to_service_ontology(
                envelope, profile_artifact, metadata or None, service_id=service_id or primary_table,
                service_name=service_name, scope=scope, design_agreement=agreement,
            )
            inspect = human and _blocking_conditions(catalog, decision.terms)
            checks.update(_verify_development_keys(
                catalog, source_paths, local_tables, stream_table=primary_table if stream else None,
                profile=profile if inspect else None, outcome_columns=decision.terms["outcome_columns"],
            ))
        except OntologyConversionError as error:
            raise BrokerError("LLM_SEMANTIC_INVALID", reason=error.code) from None
        except (ValueError, TypeError, KeyError):
            raise BrokerError("LLM_SEMANTIC_INVALID", reason=CONVERSION_FAILED) from None
        # Check local bindings while the ontology author can still correct them.
        # Leave unresolved sources and blocked decisions for enrichment and the normal gates.
        if ((not catalog.external_references or not decision.terms["accepted_external_tables"])
                and not any(gap.blocks_tasks for gap in catalog.gaps)
                and not any(action.blocked_by_gaps for action in catalog.actions)):
            try:
                fields, *_ = _compile_package_fields(catalog, decision.evidence, include_first_party_inputs=True)
            except OntologyProposalConflict as error:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason=error.reason) from None
            except ValueError:
                raise BrokerError("LLM_SEMANTIC_INVALID", reason=CONVERSION_FAILED) from None
            if (human and not fields["approved_inputs"]
                    and not any(ref.connector in approved and has_decision_clock for ref in catalog.external_references)):
                raise BrokerError("LLM_SEMANTIC_INVALID", reason="no_eligible_inputs")
        return catalog

    def propose(*extra):
        prior = getattr(service_client, "consultation_prefix", None) or {}
        if human and (registered := prior.get("registration")):
            # A registered experiment has fixed inputs. Recheck the original
            # response against the current development data and signed scope.
            saved = registered["ontology"]
            return saved, convert(saved)
        return _dispatch(
            broker, ontology_scope, (handoff, profile_artifact, *metadata, *literature, *extra),
            audit_dir=service_attempts, max_attempts=intake_max_attempts, convert=convert,
            **({"public_research": bool(approved) and not offline} if human else {}),
        )

    prior = getattr(service_client, "consultation_prefix", None) or {}
    if human and prior.get("prior_ontology"):
        # A previously closed data stop contributes concerns, never executable
        # decisions. Only the newly validated proposal can reach model design.
        envelope, initial = prior["prior_ontology"], None
    else:
        envelope, initial = propose()
    if human and (initial is None or _blocking_conditions(initial, decision.terms)):
        if initial is None:
            checks = _check_agreed_grain(profile, primary_table, source_paths[primary_table], decision.terms)
            draft = envelope["payload"]
            checks["prior_concerns"] = ([gap["description"] for gap in draft.get("gaps", [])
                                         if gap["blocks_decisions"]] or draft["open_questions"])
        else:
            checks["prior_concerns"] = list(_blocking_conditions(initial, decision.terms))
        # Preserve the first proposal and its evidence. The new proposal must pass
        # the same consent, source, key, timing and outcome checks as the first.
        _write_json(ontology_dir / "before_review.json", _call_record(envelope))
        _write_json(ontology_dir / "development_checks.json", checks)
        evidence = RoleArtifact.freeze("development-checks", "development_checks", case_id, episode_id,
                                       frozenset({"ontology"}), checks)
        envelope, initial = propose(evidence)
    _write_json(ontology_dir / "ontology_receipt.json", _call_record(envelope))
    if envelope["action"] == "request_clarification":
        # The accepted consultation is closed. Neither ask again nor invent missing consent.
        return IntakeConclusion("blocked_needs_data", decision.handoff, tuple(envelope["payload"]["open_questions"]))
    _write_json(ontology_dir / "initial_ontology.json", initial.model_dump(mode="json"))
    # Static partitions have no decision clock for a safe as-of join. They
    # can still use literature and proceed with their original inputs.
    sources = () if public_research and not has_decision_clock else approved
    ontology = enrich_ontology(
        initial, ontology_dir, design_agreement=agreement, offline=offline,
        approved_public_sources=sources, **options,
    )
    if public_research:
        references = [ref for ref in ontology.external_references if ref.connector]
        _write_json(ontology_dir / "public_research_summary.json", {
            "status": report["status"] if report else "skipped",
            "papers": len(report["papers"]) if report else 0,
            "joined": sum(ref.status == "joined" and bool(ref.provenance_sha256) for ref in references),
            "blocked": sum(ref.status == "blocked" for ref in references),
        })
    save_linkml_ontology(ontology, ontology_dir / "service_ontology.yaml")
    pending = {_catalog_id(gap["gap_id"], "gap") for gap in envelope["payload"].get("gaps", [])
               if gap.get("deployment_only")}
    conditions = tuple(dict.fromkeys(gap.description for gap in ontology.gaps if gap.gap_id in pending))
    return IntakeResult(agreement, ontology, profile, primary_table, ontology_dir,
                        ontology_dir / "operator_data_requests.json", local_tables, base_entity, required_sources,
                        require_full_coverage, conditions)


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


def _assemble_attachment(payload, sources, *, origin_column, base_table, outcome_columns, require_full_coverage,
                         modeling=None, features=None, expected_sha256=None):
    """Apply the same ASOF checks to bounded batches, keeping each ledger's original row order."""
    in_memory = isinstance(payload, bytes)
    if in_memory:
        payload, modeling, features = io.BytesIO(payload), io.BytesIO(), io.BytesIO()
    base_hash, model_hash, feature_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()

    def lines():
        for index, line in enumerate(payload):
            base_hash.update(line)
            yield line.decode("utf-8" if index else "utf-8-sig")

    reader = csv.reader(lines(), strict=True)
    header = next(reader, [])
    if not header or len(set(header)) != len(header) or any(not name.strip() for name in header):
        raise ValueError("Partition input requires a header with unique nonempty column names.")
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
    row_count = 0
    source_hashes = None
    lineage = ()
    editions = {}
    with TemporaryDirectory(prefix="pipeline-asof-") as temp:
        keys = Path(temp) / "keys.csv"
        while True:
            batch = []
            start = payload.tell()
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError("Partition input requires data rows matching the header width.")
                batch.append(row)
                if len(batch) >= 50_000 or payload.tell() - start >= 8_000_000:
                    break
            if not batch:
                break
            keys.write_bytes(_csv_bytes(key_header, [[row[i] for i in key_positions] for row in batch]))
            view = build_asof_view(keys, sources, origin_col=origin_column, base_table_id=base_table,
                                   preserve_base_text=True)
            if len(view.frame) != len(batch):
                raise ValueError("The ASOF result changed the number of base rows.")
            if require_full_coverage and any(item["unmatched_rows"] for item in view.join_lineage):
                raise ValueError("An approved source lacks full point-in-time coverage.")
            if any(item["future_leakage_rows"] for item in view.join_lineage):
                raise ValueError("An ASOF attachment used a publication after the decision time.")
            hashes = {source.table_id: view.source_hashes[source.table_id] for source in sources}
            if source_hashes is None:
                source_hashes = hashes
                lineage = tuple(dict(item, matched_rows=0, unmatched_rows=0) for item in view.join_lineage)
            elif source_hashes != hashes:
                raise ValueError("Sources changed between ASOF batches.")
            for total, part in zip(lineage, view.join_lineage, strict=True):
                total["matched_rows"] += part["matched_rows"]
                total["unmatched_rows"] += part["unmatched_rows"]
                if "selected_versions" in part:
                    by_row = editions.setdefault(part["table_id"], {})
                    for version in part["selected_versions"]:
                        record = by_row.setdefault(version["source_row"], dict(version, matched_rows=0))
                        record["matched_rows"] += version["matched_rows"]
            output_columns = [item["output_columns"][name]
                              for source, item in zip(sources, lineage, strict=True) for name in source.columns]
            output = view.frame.loc[:, output_columns]
            output.columns = selected
            numeric_csv = output.to_csv(index=False, header=not row_count).encode("utf-8")
            if features is not None:
                features.write(numeric_csv)
            feature_hash.update(numeric_csv)
            feature_rows = csv.reader(io.StringIO(numeric_csv.decode("utf-8"), newline=""), strict=True)
            combined = io.StringIO(newline="")
            writer = csv.writer(combined)
            if not row_count:
                writer.writerow(header + next(feature_rows))
            writer.writerows(row + extra for row, extra in zip(batch, feature_rows, strict=True))
            data = combined.getvalue().encode("utf-8")
            modeling.write(data)
            model_hash.update(data)
            row_count += len(batch)
    if not row_count:
        raise ValueError("Partition input requires data rows matching the header width.")
    if expected_sha256 is not None and base_hash.hexdigest() != expected_sha256:
        raise ValueError("A modeling ledger changed after partitioning.")
    for item in lineage:
        if item["table_id"] in editions:
            by_row = editions[item["table_id"]]
            item.update(selected_versions=[by_row[i] for i in sorted(by_row)], missing_rows=item["unmatched_rows"],
                        match_rate=item["matched_rows"] / row_count)
    receipt = {
        "schema_version": "pipeline-asof-attachment.v1",
        "base_sha256": base_hash.hexdigest(),
        "features_sha256": feature_hash.hexdigest(),
        "modeling_csv_sha256": model_hash.hexdigest(),
        "row_count": row_count,
        "source_hashes": source_hashes,
        "origin_column": origin_column,
        "approved_inputs": selected,
        "join_lineage": lineage,
    }
    return (modeling.getvalue(), features.getvalue(), receipt) if in_memory else receipt


def attach_modeling_tables(intake: IntakeResult, partition: ReservedDataset, *, output_dir, outcome_bindings,
                           origin_column=None, approved_inputs=None) -> ReservedDataset:
    """Attach approved as-of columns independently to development and private ledgers."""
    if approved_inputs is None:
        raise ValueError("ASOF attachment requires the design package's approved inputs.")
    decision = bind_studio_customer_decision(intake.agreement.get("handoff"),
                                      consultation_receipt=intake.agreement["consultation_receipt"],
                                      transcript=intake.agreement["transcript"])
    approved_outcomes = {(ref["table_id"], ref["column"]) for ref in decision.terms["outcome_columns"]}
    require_plain(partition.development_path)
    with partition.development_path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != partition.metadata["development_sha256"]:
            raise ValueError("A modeling ledger changed after partitioning.")
        source.seek(0)
        with io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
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
    require_plain(partition.holdout_path)
    options = {"origin_column": origin_column, "base_table": intake.primary_table,
               "outcome_columns": set(outcome_bindings), "require_full_coverage": intake.require_full_coverage}
    output_dir = Path(output_dir)
    development_path = output_dir / "development_enriched.csv"
    holdout_path = partition.holdout_path.with_name("holdout_enriched.csv")
    receipt_path = output_dir / "asof_receipt.json"
    created = []

    def create(path):
        stream = path.open("xb")
        created.append(path)
        return stream

    try:
        with (partition.development_path.open("rb") as base, create(development_path) as model,
              create(output_dir / "enriched_features.csv") as features):
            receipt = _assemble_attachment(base, sources, modeling=model, features=features,
                                           expected_sha256=partition.metadata["development_sha256"], **options)
        with partition.holdout_path.open("rb") as base, create(holdout_path) as model:
            private_receipt = _assemble_attachment(base, sources, modeling=model,
                                                   expected_sha256=partition.holdout_sha256, **options)
        if receipt["source_hashes"] != private_receipt["source_hashes"]:
            raise ValueError("Sources changed between the development and private joins.")
        receipt["ontology_sha256"] = private_receipt["ontology_sha256"] = intake.ontology.digest()
        with create(holdout_path.with_name("holdout_asof_receipt.json")) as stream:
            stream.write(json_bytes(private_receipt) + b"\n")
        with create(receipt_path) as stream:
            stream.write(json_bytes(receipt) + b"\n")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return replace(partition, development_path=development_path, holdout_path=holdout_path,
                   holdout_sha256=private_receipt["modeling_csv_sha256"],
                   metadata={**partition.metadata, "development_sha256": receipt["modeling_csv_sha256"],
                             "holdout_identity_sha256": partition.holdout_sha256,
                             "holdout_sha256": private_receipt["modeling_csv_sha256"],
                             "asof_receipt": str(receipt_path)})
