"""Stateless consultation, ontology drafting and delivery assessment for D35."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from harness.broker import AutoMessageBroker, BrokerError, CodexCLITransport, PromptRelease, RoleArtifact, RoleScope
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json, digest
from harness.model_lab.design_agreement import prepare_design_agreement
from harness.service_ontology.catalog import ServiceOntology


REPO = Path(__file__).resolve().parents[1]
CASE = "D35"
ENTITY = "service_day"
TABLE = "cta_daily"
PROFILE = "cta-source-profile"
TARGET = "rail_boardings"
CLOCK = "운행 전날 17:00 America/Chicago"
LAG = ("사후 정정 이력 미보유 — 보수적 시점 가정 기반 검증. "
       "운행일 D의 집계는 현지 D+3 00:00에 확정된 것으로 가정한다.")
ACTION = "전날 운행 준비 회의에서 다음 날 철도 승차 수요와 검토할 인력 배치 및 정비 시간대를 확인합니다."
INPUTS = ("weekday", "month", "day_of_year_sin", "day_of_year_cos", "is_weekend")
EXCLUDED = ("day_type", "bus", "total_rides")
SCOPE_FIELDS = ("recommended_track", "proposed_direction", "proposed_grain", "decision_terms", "adjustment_reason",
                "enrichment_suggestions", "infeasible_requests", "required_additional_data", "data_evidence_ids",
                "unobserved_signals")
STAGES = {"customer_simulator": "CONSULTING", "consultation": "CONSULTING", "ontology": "ONTOLOGY_BUILDING",
          "customer_assessment": "REPORTED"}
CUSTOMER = {
    "role": "시카고 CTA 철도 운영계획 담당자 역할입니다.",
    "request": "전날 17시에 다음 날 L 철도 전체 승차 수요를 보고 현장 인력과 계획 정비 시간을 검토하고 싶습니다.",
    "comparison": "최근 같은 요일 승차 수와 공휴일 달력을 먼저 봅니다. 공식 성능 기준이나 인력 한도는 확인된 바 없습니다.",
    "limits": "공개 자료를 이용하는 과거 재현 검증입니다. 노선·역별 수요나 인력·고객 영향은 이 자료로 확인할 수 없습니다.",
    "authority": "공개자료 검증 범위와 제시된 실험 기준에는 독립적으로 의견을 내고 선택할 수 있습니다. "
                 "실제 배차와 인력 운영을 승인하는 역할은 아닙니다.",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if path.exists():
        _require(path.read_bytes() == encoded, f"Recorded role evidence changed: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(encoded)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


class AuditedCodexTransport(CodexCLITransport):
    """Record the native ephemeral process and reject any completed tool activity."""

    evidence = None

    def send(self, context):
        self.evidence = None
        return super().send(context)

    def _result(self, process, final_message):
        result = super()._result(process, final_message)
        events = []
        for line in process.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        argv = process.args
        workspace = Path(argv[argv.index("-C") + 1])
        forbidden_types = {"command_execution", "mcp_tool_call", "web_search", "file_change", "collab_tool_call",
                           "dynamic_tool_call", "agent_tool_call"}
        items = {(event.get("item") or {}).get("type") for event in events}
        threads = [event.get("thread_id") for event in events if event.get("type") == "thread.started"]
        spec = self.run_spec()
        flags_match = ({"--ephemeral", "--skip-git-repo-check"} <= set(argv)
                       and argv[argv.index("-s") + 1] == "read-only"
                       and argv[argv.index("-m") + 1] == spec["model"]
                       and f'model_reasoning_effort="{spec["reasoning_effort"]}"' in argv)
        self.evidence = {
            "argv": argv, "exit_code": process.returncode, "flags_verified": flags_match,
            "workspace_empty": not any(workspace.iterdir()), "thread_starts": threads,
            "forbidden_event_types": sorted(items & forbidden_types),
            "turn_completed": any(event.get("type") == "turn.completed" for event in events),
            "provider_errors": [event.get("message") or event.get("error") for event in events
                                if event.get("type") in {"error", "turn.failed"}],
        }
        if result.status == "completed" and (self.evidence["forbidden_event_types"] or not flags_match
                or not self.evidence["workspace_empty"] or not result.provider_request_id
                or threads != [result.provider_request_id] or not self.evidence["turn_completed"]):
            return replace(result, status="rejected", output=None)
        return result


class _RoleRun:
    live = True

    def __init__(self, wave_dir, executable):
        self.directory = wave_dir / "roles"
        self.episode = wave_dir.name
        customer = AuditedCodexTransport("gpt-6-astra", executable=executable, reasoning_effort="medium",
                                         timeout_seconds=420)
        adviser = AuditedCodexTransport("gpt-6.2-sol", executable=executable, reasoning_effort="ultra",
                                        timeout_seconds=420)
        self.transports = {"customer_simulator": customer, "customer_assessment": customer,
                           "consultation": adviser, "ontology": adviser}
        self.release = PromptRelease.load(REPO / "prompts", version="2.4.0", revision="prompt-compression.1",
                                          model_config=self.run_spec())
        _require((self.release.version, self.release.revision) == ("2.4.0", "prompt-compression.1"),
                 "The exact compressed prompt release is required.")
        self.broker = AutoMessageBroker(self.release, self, authorize_attempt=self._authorize,
                                        record_attempt_result=self._record)
        self.threads = set()
        _write(self.directory / "prompt-release.json", {
            "version": self.release.version, "revision": self.release.revision, "release_id": self.release.release_id,
            "context_builder_version": self.release.context_builder_version, "models": self.run_spec()["roles"],
            "roles": {role.actor: {"prompt_sha256": role.prompt_hash, "schema_sha256": role.schema_hash}
                      for role in self.release.roles},
        })

    def run_spec(self):
        return {"provider": "codex_ephemeral_role_router", "roles": {
            actor: transport.run_spec() for actor, transport in self.transports.items()
        }}

    def _context(self, context):
        system, user = context.messages
        instruction = system[1] + "\n\nUse only the supplied artifacts. Answer directly in your assigned role.\n" + self.guidance
        return replace(context, messages=((system[0], instruction), user))

    def _authorize(self, request):
        context = self._context(request.context)
        evidence = {
            "actor": request.scope.actor, "request_id": request.request_id, "role_session_id": request.role_session_id,
            "prompt_release_id": request.prompt_release_id, "input_artifact_hashes": dict(request.input_artifact_hashes),
            "rendered_context_sha256": request.rendered_context_hash,
            "transmitted_context_sha256": digest(context.messages), "guidance": self.guidance,
            "visible_artifacts": json.loads(context.messages[1][1])["artifacts"],
        }
        _write(self.attempt / "request.json", evidence)

    def send(self, context):
        if self.replaying:
            from harness.broker.transport import TransportResult

            return TransportResult(**_read(self.attempt / "result.json"))
        transport = self.transports[context.role]
        result = transport.send(self._context(context))
        _write(self.attempt / "isolation.json", transport.evidence)
        return result

    def _record(self, _request, result):
        _write(self.attempt / "result.json", asdict(result))

    def call(self, actor, step, entries, *, action, guidance, verify=None, turn_id=None):
        scope = RoleScope(CASE, self.episode, actor, STAGES[actor])
        state = {"case_id": CASE, "episode_id": self.episode, "workflow_state": scope.stage, "step": step}
        artifacts = tuple(RoleArtifact.freeze(name, kind, CASE, self.episode, frozenset({actor}), data)
                          for name, kind, data in entries)
        folder = self.directory / "calls" / step
        accepted = list(folder.glob("*/accepted.json"))
        _require(len(accepted) <= 1, f"More than one role response was accepted for {step}.")
        self.replaying = bool(accepted)
        previous = [int(p.name) for p in folder.iterdir() if p.is_dir()] if folder.exists() else []
        failures = []
        for ordinal in range(max(previous, default=0) + 1, max(previous, default=0) + 4):
            self.attempt = accepted[0].parent if self.replaying else folder / str(ordinal)
            initial = (_read(self.attempt / "request.json") if self.replaying else {})
            self.guidance = guidance + (f"\nPrevious output failed validation: {failures[-1]}" if failures else "")
            if self.replaying:
                baseline = self.guidance
                self.guidance = initial["guidance"]
                _require(self.guidance == baseline or self.guidance.startswith(baseline + "\nPrevious output failed validation: "),
                         "The original role instruction changed.")
            request = self.broker.prepare(scope, state, artifacts, logical_request_id=step, artifact_scope="service",
                                          request_id=initial.get("request_id"), role_session_id=initial.get("role_session_id"))
            try:
                result = self.broker.send(request)
                if result.status == "completed":
                    raw = json.loads(result.output)
                    _require(raw["action"] == action, f"Action must be {action}.")
                    validate_output(raw, request.context.messages[0][1])
                    if verify:
                        verify(raw["payload"])
                    _require(result.provider_request_id not in self.threads, "Repeated ephemeral Codex thread.")
                receipt = self.broker.accept(request, result, current_state=state)
            except (BrokerError, ValueError, KeyError, TypeError) as exc:
                if self.replaying:
                    raise
                failures.append(str(exc))
                _write(self.attempt / "rejected.json", {"error": str(exc)})
                if isinstance(exc, BrokerError) and exc.code in {"LLM_RATE_LIMITED", "LLM_NOT_CONFIGURED", "LLM_PROVIDER_REJECTED"}:
                    break
                continue
            self.threads.add(result.provider_request_id)
            record = {"envelope": receipt.envelope, "envelope_sha256": digest(receipt.envelope),
                      "thread_id": result.provider_request_id, "transport": self.transports[actor].run_spec(),
                      "request_sha256": digest(_read(self.attempt / "request.json")),
                      "isolation_sha256": digest(_read(self.attempt / "isolation.json")),
                      **({"consultation_turn_id": turn_id} if turn_id else {})}
            _write(self.attempt / "accepted.json", record)
            return receipt.envelope["payload"], record
        raise RuntimeError(f"{actor}/{step} did not return an accepted role response: {failures}")


def _ref(name):
    return {"table_id": TABLE, "column": name}


def _profile(catalog):
    table = catalog.inventory[0]
    entity = catalog.entities[0]
    _require(table.table_id == TABLE and entity.entity_id == ENTITY, "Unexpected ontology profile identity.")
    physical = {col.name: col for col in table.columns}
    columns = []
    for prop in entity.properties:
        name = prop.name
        role = ("key" if name == "service_date" else "clock" if name in {"origin", "target_on"} else
                "outcome" if name == TARGET else "input" if name in INPUTS else "metadata")
        col = physical.get(name)
        deterministic = {"derived_from": [ref.model_dump(mode="json") for ref in prop.derived_from],
                         "transformation": prop.transformation} if col is None else {}
        columns.append({"name": name, "data_type": prop.data_type, "meaning": prop.meaning,
                        "nullable": col.nullable if col is not None else False, "availability": prop.availability,
                        "availability_basis": prop.availability_basis, "role": role,
                        "available_before_decision": role in {"key", "input"}, **deterministic})
    metadata = {"artifact_scope": "service", "tables": [{
        **table.model_dump(mode="json"), "asset": "Municipal daily ridership archive", "columns": columns,
        "projection_basis": "Physical publisher fields and deterministic properties derived from the service date.",
        "time_resolution": "day", "observation_period": {"start": "2022-01-01", "end": "2023-08-31"},
    }]}
    return metadata, columns


def _comparison(terms):
    gate, secondary = terms["gate"], terms["secondary_gates"]
    return (f"최근 같은 요일 등 단순 규칙과 동일한 날짜를 비교합니다. 하루 승차 건수 기준 평균 절대 오차는 "
            f"{gate['mean_max']:g} 이하, 최악 검증 구간은 {gate['worst_max']:g} 이하, 단순 규칙 대비 개선은 "
            f"{gate['min_gain']:g} 이상입니다. RMSE는 {secondary['rmse_max']:g} 이하, 예측값 구간별 최대 절대 편향은 "
            f"{secondary['max_prediction_bin_abs_bias']:g} 이하를 요구합니다. 새 후보는 현재 모델보다 "
            f"절대 오차를 {terms['min_promotion_gain']:g} 이상 줄여야 합니다. 직전 검증 대비 오차비 "
            f"{terms['warning_ratio']:g}부터 경고, {terms['degraded_ratio']:g}부터 저하를 표시합니다. "
            "현재 모델이 위 오차·보정 상한을 넘거나 저하로 분류되고 새 후보도 안전 기준을 충족하지 못하면 "
            "단순 규칙으로 전환합니다. "
            "이 수치는 과거자료 검증 제안이며 실제 인력 배치 기준은 별도로 확인합니다.")


def _consult(run, metadata, grain, terms):
    card = ("customer-card", "customer_card", CUSTOMER)
    source = (PROFILE, "data_profile", metadata)
    turns, adviser_calls, customer_calls = [], [], []

    def ask(step, guidance, *, reference=None):
        def verify(payload):
            choice = payload.get("scope_response")
            _require((choice is None if reference is None else choice and choice["proposal_turn_id"] == reference),
                     "The customer choice must refer to the displayed offer.")

        payload, record = run.call("customer_simulator", step, (card, ("dialogue", "transcript", {"turns": turns})),
                                   action="customer_turn", guidance=guidance, verify=verify)
        customer_calls.append(record)
        turns.append({"turn_id": f"customer-{len(customer_calls)}", "role": "customer", "text": payload["utterance"],
                      **({"scope_response": payload["scope_response"]} if reference else {})})
        return payload

    def consult(step, action, guidance, *, verify=None):
        turn_id = f"consultation-{len(adviser_calls) + 1}"
        payload, record = run.call("consultation", step, (("dialogue", "transcript", {"turns": turns}), source),
                                   action=action, guidance=guidance, verify=verify, turn_id=turn_id)
        adviser_calls.append(record)
        return payload, turn_id

    opening = ask("customer-opening", "Describe your operational request in natural Korean. Leave scope_response null.")
    questions, question_id = consult("operating-question", "ask_questions",
        "Ask one short Korean question about when and how the whole-system forecast would change operational review. "
        "Use only customer-1 as source_turn_ids, leave data_evidence_ids and proposal fields null.")
    turns.append({"turn_id": question_id, "role": "consultation", "text": "\n".join(questions["questions"])})
    ask("customer-operating-needs", "Answer the question in natural Korean using the card. Leave scope_response null.")

    decision_terms = {
        "original_option": opening["utterance"], "keep_original": True, "action": ACTION, "decision_time": CLOCK,
        "comparison": _comparison(terms), "grain_columns": [_ref("service_date")],
        "signal_columns": [_ref("service_date")], "outcome_columns": [_ref(TARGET)],
        "accepted_external_tables": [], "rejected_external_tables": [],
        "capacity": None, "miss_cost": None, "false_alarm_cost": None,
    }
    offer_fields = {
        "recommended_track": "reframed_prediction", "proposed_grain": grain, "adjustment_reason": "feasibility_limit",
        "data_evidence_ids": [PROFILE], "unobserved_signals": [], "decision_terms": decision_terms,
        "enrichment_suggestions": ["운행 전 공표된 미국 연방 공휴일 달력"],
        "infeasible_requests": ["공개 일 합계로는 역별 배치나 정비 가능 시간대를 직접 판단할 수 없습니다."],
        "required_additional_data": ["발행 시각이 있는 Chicago 예보", "결정 전에 확정된 과거 버스 승차 집계",
                                     "최초 공지 시각이 있는 철도 정비 및 행사 계획"],
    }

    def unchanged(payload, expected):
        changed = [key for key, value in expected.items() if payload.get(key) != value]
        _require(not changed, f"Role altered registered fields: {', '.join(changed)}.")

    offer, offer_id = consult("historical-offer", "propose_scope_adjustment",
        "Propose a historical replay in Korean and an optional next-day planning review with human approval. "
        "Independently summarize what it can answer in proposed_direction. Ask one yes/no question about "
        "accepting this specific pilot. Set source_turn_ids to [\"customer-1\",\"customer-2\"]. "
        f"Preserve these verified proposal fields exactly: {canonical_json(offer_fields)}",
        verify=lambda payload: unchanged(payload, offer_fields))
    turns.append({"turn_id": offer_id, "role": "consultation", "text": "\n".join((
        offer["proposed_direction"], decision_terms["action"], decision_terms["decision_time"], decision_terms["comparison"],
        LAG, *offer["infeasible_requests"], *offer["enrichment_suggestions"], *offer["required_additional_data"],
        *offer["questions"],
    ))})
    reply = ask("customer-scope-choice",
                "Decide independently on the exact displayed scope, limits and proposed historical test numbers. "
                "Use accept only if the proposal as presented is enough for the historical pilot. "
                f"Record your actual choice for {offer_id} and explain it in Korean.", reference=offer_id)
    choice = reply["scope_response"]["choice"]
    _write(run.directory / "scope-choice.json", {"choice": choice, "proposal_turn_id": offer_id,
                                                 "utterance": reply["utterance"], "terms_sha256": digest(terms)})
    if choice == "revise":
        revised_terms = {**decision_terms,
            "action": "전체 수요 전망을 참고할 만한지 과거 자료로 검토합니다. 운행 준비 회의에서 실제 변경을 판단하는 범위와 인력 배치 및 정비 시간대 결정은 이번 파일럿에서 제외합니다.",
            "comparison": "최근 같은 요일 기존 방식과 비교해 얼마나 나아지는지, 어느 날 크게 빗나가는지 봅니다. D+3 00:00은 실제 조회 시점이 확인된 값과 구분해 가정 결과로 보여줍니다. 수치 기준은 실험 검증에만 쓰고 실제 현장 판단 기준은 파일럿 결과를 본 뒤 검토합니다.",
        }
        revised_fields = {**offer_fields, "decision_terms": revised_terms}
        offer, offer_id = consult("historical-revision", "propose_scope_adjustment",
            "Answer the latest customer revision directly. Explain in Korean how their proposed historical-only scope "
            "addresses the difference between guaranteed and assumed availability, comparisons with recent similar weekdays "
            "and the days of largest misses. Explicitly exclude actual staffing, maintenance scheduling and operational changes. "
            "Preregistered research gates do not constitute customer operational approval and do not change as a result. "
            "Use source_turn_ids [\"customer-1\",\"customer-2\",\"customer-3\"]. Ask one new yes/no question about acceptance "
            f"of this narrower scope. Preserve these verified proposal fields exactly: {canonical_json(revised_fields)}",
            verify=lambda payload: unchanged(payload, revised_fields))
        turns.append({"turn_id": offer_id, "role": "consultation", "text": "\n".join((
            offer["proposed_direction"], revised_terms["action"], revised_terms["decision_time"], revised_terms["comparison"],
            *offer["questions"],
        ))})
        reply = ask("customer-revised-scope-choice",
                    "Independently judge whether the narrowed retrospective scope addresses your previous revision. "
                    "Approval of this study does not endorse the statistical thresholds for actual staffing or maintenance. "
                    f"Record your actual choice for {offer_id} and explain it in Korean.", reference=offer_id)
        choice = reply["scope_response"]["choice"]
        _write(run.directory / "revised-scope-choice.json", {"choice": choice, "proposal_turn_id": offer_id,
                    "utterance": reply["utterance"], "terms_sha256": digest(terms)})
    if choice == "revise":
        review_terms = {**decision_terms,
            "action": "실제 운영 변경 없이 CTA 전체 철도 승차 수요의 과거 비교표를 받아 검토합니다. 인력 배치와 정비 시간대는 별도 자료 및 권한 있는 담당자에게 맡깁니다.",
            "comparison": "최근 같은 요일을 보는 기존 방식보다 얼마나 나아지는지와 어느 날 크게 빗나가는지를 확인합니다. D+3 00:00 조회 시점은 가정으로 표시합니다. 이번 대화에서는 수치 기준에 합의하지 않습니다. 고객은 비교 결과를 확인한 뒤 어떤 오차가 업무에 중요한지 정합니다.",
        }
        review_fields = {**offer_fields, "decision_terms": review_terms}
        offer, offer_id = consult("historical-review-only", "propose_scope_adjustment",
            "Offer the retrospective comparison as a read-only customer delivery. The customer has explicitly declined to "
            "agree to numerical criteria. Do not ask them to approve any numerical research criteria, trial, or deployment. "
            "State their disagreement remains on record. Show the baseline difference, large errors by date, and the assumed "
            "availability clock. They can review the results before discussing operational criteria. Use all four customer "
            "source turns, and ask one new yes/no question limited to receiving and reviewing this historical comparison. "
            f"Preserve these verified proposal fields exactly: {canonical_json(review_fields)}",
            verify=lambda payload: unchanged(payload, review_fields))
        turns.append({"turn_id": offer_id, "role": "consultation", "text": "\n".join((
            offer["proposed_direction"], review_terms["action"], review_terms["decision_time"], review_terms["comparison"],
            *offer["questions"],
        ))})
        reply = ask("customer-review-only-choice",
                    "Make your own choice about receiving and reviewing the retrospective comparison. The adviser has "
                    "recorded your objection to fixed numerical criteria, and your choice does not approve any numbers or "
                    f"operational change. Record your actual choice for {offer_id} and explain it in Korean.", reference=offer_id)
        choice = reply["scope_response"]["choice"]
        _write(run.directory / "review-only-scope-choice.json", {"choice": choice, "proposal_turn_id": offer_id,
                    "utterance": reply["utterance"], "terms_sha256": digest(terms)})
    _require(choice == "accept", f"The simulated customer chose {choice}. The historical pilot has no accepted scope.")

    locked = {key: offer.get(key) for key in SCOPE_FIELDS}
    sources = [turn["turn_id"] for turn in turns if turn["role"] == "customer"]
    handoff, handoff_id = consult("accepted-handoff", "submit_consultation_handoff",
        "Summarize the accepted customer workflow and historical limitations in natural Korean. No performance claims. "
        f"Use source_turn_ids={canonical_json(sources)}, questions=null, ready_for_ontology=true and ready_for_training=false. "
        f"Return the approved fields unchanged: {canonical_json(locked)}",
        verify=lambda payload: unchanged(payload, locked))
    turns.append({"turn_id": handoff_id, "role": "consultation", "text": handoff["customer_brief"]})
    receipt = {"handoff_accepted": True, "calls": adviser_calls, "customer_calls": customer_calls,
               "transcript_prefix_sha256": digest(turns)}
    _write(run.directory / "consultation-transcript.json", turns)
    _write(run.directory / "consultation-receipt.json", receipt)
    _write(run.directory / "consultation-handoff.json", handoff)
    return handoff, receipt, turns


def _agreement(handoff, receipt, turns, catalog):
    table = catalog.inventory[0]
    names = [column.name for column in table.columns]
    native_types = {"service_date": "date", "origin": "timestamp", "target_on": "timestamp", "day_type": "text"}
    native_profile = {"schema_version": "model-lab-source-profile.v1", "tables": [{
        "table_id": TABLE, "rows": table.rows, "sha256": table.sha256,
        "columns": [{"name": col.name, "data_type": native_types.get(col.name, "number"),
                     "nullable": bool(col.nullable)} for col in table.columns],
    }]}
    register = {"schema_version": "consultation-design-sources.v1", "source_profile_sha256": digest(native_profile),
                "physical_sources": {TABLE: {"columns": names, "source_url": table.source_url, "license": table.license,
                                             "external": False, "availability": "unverified",
                                             "availability_column": None, "evidence": LAG}},
                "tables": {TABLE: {"kind": "physical", "source_url": table.source_url, "license": table.license,
                                   "decision_time": CLOCK, "decision_day_offset": -1,
                                   "roles": {"identity": ["service_date"], "origin": None, "available_on": None,
                                             "target_on": None, "inputs": ["service_date"], "outcomes": [TARGET]},
                                   "lineage": {name: [_ref(name)] for name in names}, "review_conditions": [LAG]}}}
    return prepare_design_agreement(handoff, consultation_receipt=receipt, transcript=turns, source_profile=native_profile,
                                    source_register=register).business_requirements()


def _draft_ontology(run, catalog, metadata, columns, handoff):
    entity = catalog.entities[0]
    entity_structure = {"name": ENTITY, "grain": entity.grain, "source_artifact_id": PROFILE, "source_table_id": TABLE,
                        "key_columns": ["service_date"], "available_at_column": None, "source_status": "materialized"}
    property_structure = {col["name"]: {key: col[key] for key in ("data_type", "role", "availability")}
                          for col in columns}
    references = {}
    connector_clocks = {"public_holidays": "published_at", "weather_forecast": "issued_at"}
    for ref in catalog.external_references:
        dates = ref.parameters.model_dump(exclude_none=True) if ref.parameters else {}
        right = ref.right_on or None
        references[ref.reference_id] = {
            "status": ref.status, "source_artifact_id": None, "connector": ref.connector,
            "parameters": {key: dates[key] for key in ("country", "latitude", "longitude", "date_start", "date_end")
                           if key in dates} or None,
            "base_entity": ref.base_entity, "left_on": ref.left_on or None, "right_on": right,
            "join_keys": right or [], "effective_at_column": right[0] if right else None,
            "published_at_column": ref.published_at_column or connector_clocks.get(ref.connector),
        }
    gaps = {gap.gap_id: {"affected_entities": gap.affected_entities, "blocks_decisions": gap.blocks_tasks,
                        "required_source": gap.required_source or gap.description, "resolution": "service_operator",
                        "data_category": gap.data_category or "historical_archive", "join_keys": gap.join_keys or None,
                        "required_columns": gap.required_columns or None,
                        "required_timestamp_column": gap.required_timestamp_column,
                        "expected_cadence": gap.expected_cadence, "reference_id": gap.reference_id}
            for gap in catalog.gaps}
    actions = {action.action_id: {"entity_name": action.entity_id, "decision_time": CLOCK, "target_property": TARGET}
               for action in catalog.actions}
    required = {"entity": entity_structure, "properties_by_column": property_structure, "references_by_id": references,
                "gaps_by_id": gaps, "actions_by_id": actions, "excluded_inputs": list(EXCLUDED)}

    def fields(row, expected):
        return all((val == row.get(key) or (isinstance(val, dict) and isinstance(row.get(key), dict)
                    and val == {k: v for k, v in row[key].items() if v is not None})) for key, val in expected.items())

    def collection(items, key, expected):
        indexed = {item[key]: item for item in items}
        return (len(items) == len(indexed) and indexed.keys() == expected.keys()
                and all(fields(indexed[name], doc) for name, doc in expected.items()))

    def verify(payload):
        entities = payload["entities"]
        _require(len(entities) == 1 and fields(entities[0], entity_structure)
                 and collection(entities[0]["properties"], "column", property_structure),
                 "Ontology proposal changed a registered entity, property role or time availability.")
        _require(payload["decision_grain"] == entity.grain and not payload["relationships"]
                 and set(payload["excluded_inputs"]) == set(EXCLUDED)
                 and collection(payload["external_references"], "reference_id", references)
                 and collection(payload["gaps"], "gap_id", gaps) and collection(payload["actions"], "action_id", actions),
                 "Ontology proposal changed a registered reference, gap, action, or excluded input.")

    proposal, receipt = run.call("ontology", "base-ontology", (
        ("accepted-handoff", "consultation_handoff", handoff), (PROFILE, "data_profile", metadata),
    ), action="propose_ontology", verify=verify, guidance=(
        "Draft the service ontology from the actual profiled source and accepted decision. "
        "Use the exact structural parameters below. Each *_by_id key becomes the appropriate ID field in a list. "
        "The properties_by_column keys become property column names. Write your own concise Korean descriptions, "
        "reference rationales, and limitations. Treat schedule labels as unverified at the decision time. "
        "Describe historical-only bus use, and explain why total_rides includes the outcome. Preserve forecast issue/valid "
        "time and holiday publication requirements. Use relationships=[], decision_grain equal to the entity grain. "
        f"Verified structure: {canonical_json(required)}"
    ))
    doc = catalog.model_dump(mode="json")
    draft_entity = proposal["entities"][0]
    doc["entities"][0]["description"] = draft_entity["meaning"]
    descriptions = {item["column"]: item["meaning"] for item in draft_entity["properties"]}
    for prop in doc["entities"][0]["properties"]:
        prop["meaning"] = descriptions[prop["name"]]
    for field, key, text in (("external_references", "reference_id", "rationale"), ("gaps", "gap_id", "description"),
                             ("actions", "action_id", "description")):
        drafted = {item[key]: item[text] for item in proposal[field]}
        for row in doc[field]:
            row[text] = drafted[row[key]]
    for ref in doc["external_references"]:
        ref["published_at_column"] = references[ref["reference_id"]]["published_at_column"]
    if proposal["open_questions"]:
        doc["scope"] += " " + " ".join(proposal["open_questions"])
    return ServiceOntology.model_validate(doc), receipt


def run_wave1_roles(wave_dir, executable, terms):
    """Bind the accepted pilot and registerable source-grounded ontology drafts."""
    wave_dir = Path(wave_dir)
    profile = _read(wave_dir / "ontology-profile.json")
    catalog = ServiceOntology.model_validate(profile["base_ontology"])
    metadata, columns = _profile(catalog)
    run = _RoleRun(wave_dir, executable)
    handoff, receipt, turns = _consult(run, metadata, catalog.entities[0].grain, terms)
    agreement = _agreement(handoff, receipt, turns, catalog)
    ontology, ontology_receipt = _draft_ontology(run, catalog, metadata, columns, handoff)
    ontology_path, agreement_path = wave_dir / "ontology-base.json", wave_dir / "design-agreement.json"
    _write(ontology_path, ontology.model_dump(mode="json"))
    _write(agreement_path, {**agreement, "timestamp_trust": "tier_2_csv_conservative_lag",
                            "conservative_lag_assumption": LAG})
    _write(run.directory / "ontology-receipt.json", {**ontology_receipt,
                                                    "input_profile_sha256": digest(profile),
                                                    "ontology_sha256": digest(ontology.model_dump(mode="json"))})
    return ontology_path, agreement_path


def assess_wave(wave_dir, executable, packet, *, correction=False):
    """Obtain an independent customer reading of the observed wave evidence."""
    wave_dir = Path(wave_dir)
    suffix = "-corrected" if correction else ""
    _write(wave_dir / f"customer-packet{suffix}.json", packet)
    run = _RoleRun(wave_dir, executable)
    correction_guidance = (
        " This is a new assessment of the same wave using the clarified model identity. Identify the official "
        "candidate by its confirmed ensemble ID and keep the development best single model separate."
        if correction else ""
    )
    def verify(payload):
        reason = payload["reason"].strip()
        _require(bool(reason), "Customer assessment needs a concrete reason.")
        if correction:
            _require("convex_blend" in reason or "앙상블" in reason,
                     "Identify the official ensemble in the assessment.")

    assessment, record = run.call("customer_assessment", f"delivery-assessment{suffix}", (
        ("customer-card", "customer_card", CUSTOMER), ("wave-delivery", "customer_report", packet),
    ), action="assess_delivery", guidance=(
        "Respond as the rail operating planner. Use the displayed evidence, including any prior-wave summaries, to assess "
        "what is usable for next-day review, what decision actually changed, what remaining gap matters, and your next "
        "operating step. Write the reason in natural Korean. Distinguish retrospective performance from a field result. "
        "Do not infer unavailable results, demand a successful ML promotion, or invent a staffing effect."
        + correction_guidance
    ), verify=verify)
    _write(wave_dir / f"customer-assessment{suffix}.json", assessment)
    _write(wave_dir / f"customer-assessment{suffix}-receipt.json", {**record, "customer_packet_sha256": digest(packet)})
    return assessment
