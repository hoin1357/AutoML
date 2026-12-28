"""Report-only publication of an app-role stop before static model freeze.

Publish only in the authenticated worker continuation. The immutable aggregate
record lives in the project; a separate exclusive host commitment pins its exact
bytes to a consumed claim. Neither project files alone nor this DEV receipt
authorize model selection, data access, scoring, prediction or official credit.
"""
from __future__ import annotations

from contextlib import contextmanager
from html import escape
import math
import os
from pathlib import Path
import re
import sqlite3
import stat

from ._artifact_io import ArtifactIntegrityError, json_bytes, require_plain, sha256
from ._llm_json import loads
from .assessment_host import AssessmentHostRegistry, ClaimedAssessmentHost
from .assessment_worker import AssessmentSearchResult
from .broker.codex_transport import _prompt_message
from .broker.transport import wire_schema_json
from .contracts.common import canonical_sha256
from .model_lab.declarative_dev_evidence import measured_dev_rows
from .model_lab.declarative_final_choice import AssessmentChoicePacket, build_freeze_choice, build_freeze_recovery, decode_assessment_choice
from .model_lab.declarative_finish_evidence import verify_prospective_search_finish
from .model_lab.declarative_sealed_receiver import PrefinalRelayEvidence

_SCHEMA = "static-search-development-report.v1"
_DIRECT = "static-search-turn-report.v1"
_ID = re.compile(r"[a-f0-9]{32}\Z")
_RECEIPT = "development_receipt.json"
_MAX_RECEIPT = 64 * 1024
_ACTIONS = {"report": "현재 탐색 결과를 보고", "hold": "연구 보류", "separate_study": "별도 연구 제안"}
_FORMATS = ("development_report", "development_markdown")
_UNAVAILABLE = (ValueError, OSError, TypeError, KeyError, AttributeError,
                ArtifactIntegrityError, OverflowError, sqlite3.Error)
# Keys and paths defined entirely by the application. Never resolve a path from
# a client or a receipt. No model, prediction, protected source, or data rows.
_PLAN = "run/05_splits/"
_SEARCH = "run/07_design_run/"
_STOP = "run/08_assessment/"
_FILES = {"meta": ("meta.json", 2_000_000),
          "plan": (_PLAN + "final_plan_receipt.json", 16_384),
          "worker_plan": (_PLAN + "worker_plan.json", 128_000),
          "recipe": (_PLAN + "recipe.json", 2_000_000),
          "contract": (_PLAN + "execution_contract.json", 2_000_000),
          "finish": (_PLAN + "prospective_search_finish.json", 4096),
          "state": (_SEARCH + "orchestration_state.json", 16 * 1024**2),
          "admission": (_STOP + "admission.json", 8192),
          "choice": (_STOP + "freeze_choice.json", 16_384),
          "outcome": (_STOP + "outcome.json", 16_384),
          "request": (_STOP + "freeze_request_json", 2_000_000),
          "response": (_STOP + "freeze_response_json", 32_768),
          "diagnostic": (_STOP + "freeze_diagnostic_json", 16_384)}


def _require(condition):
    if not condition:
        raise ValueError("No verified Search-only development report.")


def _id(value):
    _require(type(value) is str and _ID.fullmatch(value))
    return value


def _plain_dir(path, private=False):
    mode = require_plain(path).st_mode
    _require(stat.S_ISDIR(mode) and (not private or not mode & 0o077))
    return path


@contextmanager
def _directory_fd(root, parts):
    """Traverse only fixed plain directories; retain the checked fd on races."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, dir_flags)
    try:
        for part in parts:
            child = os.open(part, dir_flags, dir_fd=parent)
            os.close(parent)
            parent = child
        yield parent
    finally:
        os.close(parent)


def _read(root, relative, limit):
    parts = relative.split("/")
    with _directory_fd(root, parts[:-1]) as parent:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= limit)
            raw = stream.read(limit + 1)
            _require(len(raw) == info.st_size)
            return raw


def _anchor(ledger, project, claim_id, *, create=False):
    store = _id(ledger.store_id)
    private = _plain_dir(ledger.path.parent, private=True)
    folder = private / ("development-publication-" + store)
    # No host commitment may live inside the research/project tree.
    _require(not folder.resolve().is_relative_to(project.parent.resolve()))
    if create:
        folder.mkdir(mode=0o700, exist_ok=True)
        # Persist this directory's entry in the host store before allowing a
        # receipt to commit. Another writer may have just created it.
        with _directory_fd(private, ()) as parent_fd:
            os.fsync(parent_fd)
    _plain_dir(folder, private=True)
    return folder, _id(claim_id) + ".json"


def _role(packet, relay, authority):
    _require(type(packet) is AssessmentChoicePacket and packet.phase == "freeze"
             and type(relay) is PrefinalRelayEvidence)
    ctx = packet.role_context
    _require((ctx.role, ctx.schema_name) == ("model_design", "DeclarativeFreezeChoice"))
    raw = _verified_response(ctx, (relay.request_json, relay.response_json, relay.diagnostic_json), authority)
    return decode_assessment_choice(packet, raw)


def _verified_response(ctx, envelopes, authority):
    """Binding and unknown-usage checks shared by both distinct stop wires."""
    q, a, diag = map(loads, envelopes)
    prompt = "\n\n".join(_prompt_message(role, msg, ctx.schema_name) for role, msg in ctx.messages)
    wire = wire_schema_json(ctx, prompt)
    body = {"request_id": _id(q["request_id"]), "role": ctx.role, "schema_name": ctx.schema_name,
            "requested_model": authority.model, "requested_effort": authority.effort,
            "messages": [list(m) for m in ctx.messages], "schema_json": wire,
            "agent_message": prompt + "\n\n<output_schema>\n" + wire + "\n</output_schema>",
            "relay_scope": "assessment_research_only", "assessment_authority_sha256": authority.authority_sha256}
    digest = canonical_sha256(body)
    raw = a["raw_response"]
    _require(q == {**body, "request_sha256": digest} and a == {"request_id": q["request_id"],
             "request_sha256": digest, "raw_response": raw} and type(raw) is str)
    expected = {"request_sha256": digest, "response_sha256": sha256(raw.encode()),
        "assessment_authority_sha256": authority.authority_sha256, "relay_status": "raw_response_received",
        "relay_scope": "assessment_research_only", "provider_verified": False, "actual_model": None,
        "provider_request_id": None, "input_tokens": None, "output_tokens": None, "cost": None,
        "official_action_authorized": False, "source_access_authorized": False, "research_action_authorized": False,
        "provider_authenticated_authority": False, "research_response_eligible": True, "schema_status": "schema_valid"}
    _require(json_bytes(expected) == json_bytes(diag))
    return raw


def _rows(state, max_calls):
    entries = state["declarative_measurements"]
    _require(type(entries) is list and len(entries) <= min(max_calls, 24))
    measured = measured_dev_rows(state)
    completed = [e for e in entries if e.get("evaluation_status") == "completed"]
    # Do not silently hide corrupt or nonfinite completed measurements.
    _require(len(measured) == len(completed))
    rows = []
    for row in measured:
        _require(all(math.isfinite(row[k]) for k in ("mean_score", "worst_score")))
        rows.append({k: row[k] for k in ("experiment_id", "measurement_kind", "metric_id", "minimize",
                                          "fold_count", "search_rows", "mean_score", "worst_score")} |
                    {"tool_id": row.get("estimator_id") or row["rule_id"]} |
                    ({"training_objective": row["training_objective"]} if "training_objective" in row else {}))
    return rows


_RETRY = {"rejection": (_STOP + "freeze_rejection_01.json", 4096),
          "retry_attempt": (_STOP + "freeze_retry_attempt.json", 4096)}
_FILES["attempt"] = (_STOP + "freeze_attempt.json", 4096)


_COMMON = {k: _FILES[k] for k in ("meta", "plan", "worker_plan", "recipe", "contract", "state")}
_DIRECT_FILES = {**_COMMON, "request": (_STOP + "search_report_request_json", 2_000_000),
                 "response": (_STOP + "search_report_response_json", 6 * 1024**2 + 4096),
                 "diagnostic": (_STOP + "search_report_diagnostic_json", 16_384)}


def _evidence(project, files):
    return {k: _read(project, name, limit) for k, (name, limit) in files.items()}


def _only_stop(project, files):
    # Refuse a mixed or ambiguous study rather than inferring a stage from a
    # mutable status flag. Directory metadata only; never open a model or an
    # evaluator result. This does not assert the global state of other stores.
    names = {Path(file).name for file, _ in files.values()
             if file.startswith(_STOP)}
    with _directory_fd(project, ["run", "08_assessment"]) as fd:
        _require(not os.fstat(fd).st_mode & 0o077)
        with os.scandir(fd) as children:
            _require(all(c.name in names or c.name == _RECEIPT for c in children))


def _host_fields(authority, claim_id, project):
    _require(authority.final_capable is True and authority.project_id == _id(project.name))
    markers = [s.startswith("synthetic:") for s in (authority.receipt.source.family,
               authority.receipt.source.edition, *authority.receipt.source.aliases)]
    _require(all(markers) or not any(markers))
    return {"project_id": project.name, "claim_id": _id(claim_id), "authority_sha256": authority.authority_sha256,
            "source_receipt_sha256": authority.receipt.receipt_sha256, "development_sha256": authority.development_sha256,
            "approved_scope_sha256": authority.approved_scope_sha256, "fixture_only": all(markers)}


def _verify_bindings(claim, search, project, docs, host):
    from .studio import assessment_scope_sha256
    auth = claim.authority
    meta, plan, state = (docs[k] for k in ("meta", "plan", "state"))
    comp = search.compilation
    recipe_sha = canonical_sha256(docs["recipe"])
    state_sha = canonical_sha256(state)
    plan_receipt_sha = canonical_sha256(plan)
    binding = state["binding"]
    _require(meta["id"] == project.name and meta.get("assessment_mode") is True
             and meta.get("provider") == "dot-assessment-research-mailbox"
             and assessment_scope_sha256(meta["message"], meta["research_mode"]) == auth.approved_scope_sha256
             and state_sha == search.search_state_sha256 == canonical_sha256(search.search_state)
             and state["fixture_only"] is host["fixture_only"] and state.get("official_evaluation") is False
             and state.get("confirmation") is None and state.get("selected_bundle_id") is None)
    _require(plan_receipt_sha == search.plan_receipt_sha256 == binding["assessment_plan_receipt"]
             and plan["host_authority_sha256"] == auth.authority_sha256 == binding["assessment_host_authority"]
             and comp.plan_sha256 == plan["compiled_plan_sha256"] == binding["assessment_plan"]
             and comp.authority_sha256 == plan["plan_authority_sha256"] == binding["assessment_authority"]
             and plan["exact_worker_plan_sha256"] == canonical_sha256(docs["worker_plan"])
             and plan["recipe_sha256"] == recipe_sha == binding["recipe"] == canonical_sha256(comp.recipe)
             and binding["contract"] == canonical_sha256(docs["contract"]) == canonical_sha256(comp.contract.model_dump(mode="json"))
             and binding["development"] == auth.development_sha256
             and (host["fixture_only"] or (binding.get("source_intake_receipt_sha256") == host["source_receipt_sha256"]
                  and binding.get("approved_scope_sha256") == host["approved_scope_sha256"])))
    return recipe_sha, state_sha, plan_receipt_sha


def _verify_new(output, claim, search, choice, relay, packet):
    _require(type(claim) is ClaimedAssessmentHost and type(search) is AssessmentSearchResult
             and search.ready_for_freeze_choice() and search.assessment_host_authority_sha256 == claim.authority_sha256
             and claim.verify_source() == claim.authority.receipt.receipt_sha256)
    project = output.parent.parent
    _require(output == project / _STOP.rstrip("/") and _plain_dir(output, private=True))
    auth = claim.authority
    host = _host_fields(auth, claim.claim_id, project)
    retry = packet.role_context.is_recovery
    _require(type(retry) is bool)
    files = _FILES | (_RETRY if retry else {})
    _only_stop(project, files)
    raw = _evidence(project, files)
    docs = {k: loads(v) for k, v in raw.items() if k not in ("request", "response", "diagnostic")}
    admission, state, comp = docs["admission"], docs["state"], search.compilation
    recipe_sha, state_sha, plan_receipt_sha = _verify_bindings(claim, search, project, docs, host)
    evidence = search.finish_evidence
    finish = verify_prospective_search_finish(state=state, request_json=evidence["finish_request_json"],
        response_json=evidence["finish_response_json"], diagnostic_json=evidence["finish_diagnostic_json"],
        expected_host_authority_sha256=auth.authority_sha256, expected_model=auth.model, expected_effort=auth.effort,
        feature_transform_version=getattr(auth, "feature_transform_version", None))
    _require(json_bytes(docs["finish"]) == json_bytes({"search_finish_sha256": finish, "state_sha256": state_sha,
             "official_access_authorized": False})
             and json_bytes(admission) == json_bytes({"fixture_only": host["fixture_only"], "official_evaluation": False,
             "authority_sha256": auth.authority_sha256, "plan_receipt_sha256": plan_receipt_sha,
             "search_state_sha256": state_sha, "search_finish_sha256": finish, "recipe_sha256": recipe_sha}))
    base = build_freeze_choice(state, authority_sha256=comp.authority_sha256, recipe_sha256=recipe_sha,
        comparison_rule_id=comp.baseline_decision["rule_id"] if comp.baseline_decision is not None else None)
    attempt = {"role": "model_design", "schema_name": "DeclarativeFreezeChoice", "transport_status": "completed",
               "provider_verified": False, "input_tokens": None, "output_tokens": None, "cost": None}
    _require(json_bytes(docs["attempt"]) == json_bytes(attempt))
    if retry:
        rejected = docs["rejection"]
        _require(json_bytes(docs["retry_attempt"]) == json_bytes(attempt) and
                 re.fullmatch(r"[a-f0-9]{64}", rejected["relay_sha256"]) and
                 json_bytes(rejected) == json_bytes({"phase": "freeze", "attempt_ordinal": 1, "reason": rejected["reason"],
                 "packet_sha256": base.digest(), "relay_sha256": rejected["relay_sha256"], "official_access_authorized": False}))
        base = build_freeze_recovery(base, rejection_sha256=canonical_sha256(rejected), code=rejected["reason"])
    _require(type(packet) is AssessmentChoicePacket and packet == base)
    _require((raw["request"], raw["response"], raw["diagnostic"]) ==
             (relay.request_json, relay.response_json, relay.diagnostic_json)
             and json_bytes(choice) == json_bytes(_role(packet, relay, auth)) == json_bytes(docs["choice"]))
    action = choice["decision"]["action"]
    outcome = docs["outcome"]
    calls = outcome["followup_role_calls"]
    _require(action in _ACTIONS and type(calls) is int and calls == 1 + int(retry) and
             json_bytes(outcome) == json_bytes({"status": action, "fixture_only": host["fixture_only"],
             "official_evaluation": False, "provider_verified": False, "usage_accounting": "unknown",
             "followup_role_calls": calls, "research_decision": choice["decision"]}))
    return {"schema": _SCHEMA, **host, "action": action, "cited_baseline_id": choice["decision"]["baseline_id"],
            "retry": retry, "measured": _rows(state, auth.max_calls),
            "evidence_sha256": {k: sha256(v) for k, v in raw.items()}}


def write_search_report_receipt(output, claim, search, live, relay):
    """Only the fresh worker can commit a direct Search-stage role stop.

    The terminal control path supplies both in-memory app state identity and
    exact role wire. Do not reinterpret an old status or request a freeze,
    fit, source, confirmation, or evaluator. An incomplete write stays spent.
    """
    from .broker.release import canonical_json
    from .model_lab.declarative_assessment import _verified_compilation, _write_once
    from .model_lab.orchestration.context import trusted_declarative_dev_instruction
    from .model_lab.orchestration.declarative_controller import LiveSearchReport
    from .model_lab.orchestration.schema import (assessment_search_schema_name, declarative_assessment_search_schema,
                                                  decode_declarative_assessment_search_turn)
    output = Path(output).absolute()
    project = output.parent.parent
    _require(type(claim) is ClaimedAssessmentHost and type(search) is AssessmentSearchResult
             and output == project / _STOP.rstrip("/") and type(live) is LiveSearchReport
             and search.status == "search_only" and search.finish_evidence is None
             and search.development_csv is None and search.search_state_sha256 == live.state_sha256
             and search.assessment_host_authority_sha256 == claim.authority_sha256
             and claim.verify_source() == claim.authority.receipt.receipt_sha256)
    auth = claim.authority
    host = _host_fields(auth, claim.claim_id, project)
    _verified_compilation(search.compilation, app_owned=not host["fixture_only"])
    raw = _evidence(project, _COMMON)
    docs = {k: loads(v) for k, v in raw.items()}
    _verify_bindings(claim, search, project, docs, host)
    state, ctx = docs["state"], live.context
    version = getattr(auth, "feature_transform_version", None)
    schema = canonical_json(declarative_assessment_search_schema(feature_transform_version=version))
    instruction = trusted_declarative_dev_instruction(assessment_mode="fixture" if host["fixture_only"] else "app-owned",
                                                       feature_transform_version=version)
    _require(ctx.role == "model_design" and ctx.schema_name == assessment_search_schema_name(version)
             and ctx.schema_json == schema and len(ctx.messages) == 2
             and ctx.messages[0] == ("system", instruction) and ctx.messages[1][0] == "user"
             and state["binding"].get("feature_transform_version") == version
             and state["binding"]["schema"] == sha256(schema.encode())
             and state["binding"]["instruction"] == sha256(instruction.encode())
             and state["binding"]["decision_policy"] == "trusted_declarative_assessment"
             and state.get("prospective_assessment_search") is True
             and state["status"] == "search_only" and state["phase"] == "DONE"
             and state["stop_reason"] == "report_dev_results" and "search_finish_receipt" not in state)
    reply = _verified_response(ctx, relay, auth)
    _require(reply == live.raw_response)
    choice = decode_declarative_assessment_search_turn(loads(reply), feature_transform_version=version)
    cited = choice["recommended_bundle_id"]
    measured = _rows(state, auth.max_calls)
    _require(choice["action"] == "report_dev_results" and choice["reason"] == state["stop_rationale"]
             and state["research"]["decision"] == {"action": "report_dev_results", "source": "researcher",
                 **({"experiment_id": cited} if cited is not None else {})}
             and measured and (cited is None or cited in {r["experiment_id"] for r in measured
                                                        if r["measurement_kind"] == "model"}))
    output.mkdir(mode=0o700, exist_ok=False)
    for key, body in zip(("request", "response", "diagnostic"), relay, strict=True):
        name, limit = _DIRECT_FILES[key]
        _require(type(body) is bytes and 0 < len(body) <= limit)
        _write_once(output / Path(name).name, body)
        raw[key] = body
    _only_stop(project, _DIRECT_FILES)
    _require(raw == _evidence(project, _DIRECT_FILES))
    return _commit_development(output, claim, {"schema": _DIRECT, **host, "action": "report_dev_results",
        "recommended_experiment_id": cited, "measured": measured,
        "evidence_sha256": {k: sha256(v) for k, v in raw.items()}})


def write_development_receipt(output, claim, search, choice, relay, packet):
    """Write once after a valid freeze-phase stop. No historical reconstruction."""
    output = Path(output).absolute()
    return _commit_development(output, claim, _verify_new(output, claim, search, choice, relay, packet))


def _commit_development(output, claim, record):
    from .model_lab.declarative_assessment import _write_once
    project = output.parent.parent
    body = json_bytes(record)
    _require(len(body) <= _MAX_RECEIPT)
    anchor, key = _anchor(claim.intake_ledger, project, claim.claim_id, create=True)
    _write_once(output / _RECEIPT, body)
    commit = {"schema": record["schema"], "project_id": project.name, "claim_id": claim.claim_id,
              "authority_sha256": claim.authority_sha256, "receipt_sha256": sha256(body)}
    _write_once(anchor / key, json_bytes(commit))
    _require(_read_verified(project, claim.authority, claim.claim_id, claim.intake_ledger) == record)
    return commit["receipt_sha256"]


def _read_verified(project, authority, claim_id, intake):
    host = _host_fields(authority, claim_id, project)
    anchor, key = _anchor(intake, project, claim_id)
    commit = loads(_read(anchor, key, 4096))
    raw = _read(project, _STOP + _RECEIPT, _MAX_RECEIPT)
    schema = commit["schema"]
    _require(schema in (_SCHEMA, _DIRECT) and commit == {"schema": schema, "project_id": project.name,
             "claim_id": claim_id, "authority_sha256": authority.authority_sha256, "receipt_sha256": sha256(raw)})
    record = loads(raw)
    common = {"schema", *host, "action", "measured", "evidence_sha256"}
    if schema == _DIRECT:
        _require(record.keys() == common | {"recommended_experiment_id"} and record["action"] == "report_dev_results")
        files = _DIRECT_FILES
    else:
        _require(type(record["retry"]) is bool and record.keys() == common | {"retry", "cited_baseline_id"}
                 and record["action"] in _ACTIONS)
        files = _FILES | (_RETRY if record["retry"] else {})
    _only_stop(project, files)
    _require(record["schema"] == schema and json_bytes({k: record[k] for k in host}) == json_bytes(host)
             and record["evidence_sha256"] == {k: sha256(v) for k, v in _evidence(project, files).items()})
    return record


def verified_search_report_terminal(project, claim, search):
    """Do not turn an uncommitted worker assertion into a successful exit."""
    try:
        _require(type(claim) is ClaimedAssessmentHost and type(search) is AssessmentSearchResult
                 and search.status == "search_only" and search.assessment_host_authority_sha256 == claim.authority_sha256)
        rec = _read_verified(Path(project).absolute(), claim.authority, claim.claim_id, claim.intake_ledger)
        return rec["schema"] == _DIRECT and sha256(json_bytes(rec)) == search.development_receipt_sha256
    except _UNAVAILABLE:
        return False


class DevelopmentPublication:
    """Read only a host-committed Search stop. No prediction API or final loader."""
    def __init__(self, registry, projects_root):
        _require(type(registry) is AssessmentHostRegistry)
        self.registry = registry
        self._projects = Path(projects_root).absolute()

    def read(self, project_id):
        try:
            identity = self.registry.claimed_for_publication(_id(project_id))
            return _read_verified(self._projects / project_id, identity.authority, identity.claim_id, self.registry._intake)
        except _UNAVAILABLE:
            raise ValueError("검증된 개발 탐색 보고서가 없습니다.") from None

    def details(self, project_id):
        try:
            rec = self.read(project_id)
        except ValueError:
            return None
        return {"development_report_verified": True, "development_action": rec["action"],
                "development_report_formats": list(_FORMATS), "fixture_only": rec["fixture_only"],
                "official_evaluation": False, "provider_verified": False}

    def report(self, project_id, kind):
        _require(kind in _FORMATS)
        rec = self.read(project_id)
        return _render(rec, markdown=kind == "development_markdown")


def _render(rec, *, markdown):
    title = "개발 탐색 보고서"
    label = "합성 자료 · 기능 검증" if rec["fixture_only"] else "실자료 · 개발 탐색"
    if rec["action"] == "report_dev_results":
        decision = "탐색 단계에서 측정값만 보고하고 종료"
        if rec.get("recommended_experiment_id"):
            decision += " · 연구 역할이 개발 단계에서만 추천한 실험: " + rec["recommended_experiment_id"]
    else:
        decision = _ACTIONS[rec["action"]]
    if rec.get("cited_baseline_id"):
        decision += " · 참고한 기준선: " + rec["cited_baseline_id"]
    scope = ("등록된 개발 데이터의 교차검증 결과입니다. 이 결정은 모델 동결을 요청하지 않았습니다. "
             "Confirmation 및 독립 최종평가 점수, 배포 적합성, 새 입력 예측을 입증하지 않습니다.")
    usage = "앱의 연구 역할 응답을 확인했습니다. 실제 제공 모델, 토큰 사용량과 비용은 확인되지 않았습니다."
    headers = ("실험 ID", "종류", "도구", "학습 손실", "평가 지표", "유리한 방향", "폴드 수", "탐색 행", "평균 점수", "최악 폴드 점수")
    losses = {"mse": "제곱오차 (mse)", "mae": "절대오차 (mae)", "logloss": "로그 손실 (logloss)"}
    rows = [(r["experiment_id"], "기준선" if r["measurement_kind"] == "baseline" else "모델",
             r["tool_id"], ("해당 없음" if r["measurement_kind"] == "baseline" else
                            losses.get(r.get("training_objective"), "미기록")),
             r["metric_id"], "낮을수록" if r["minimize"] else "높을수록",
             r["fold_count"], r["search_rows"], str(r["mean_score"]), str(r["worst_score"])) for r in rec["measured"]]
    empty = "확인된 탐색 측정값이 없습니다."
    if markdown:
        def md(value):
            return re.sub(r"([\\|`*_\[\]~])", r"\\\1", escape(str(value))).replace("\n", " ")
        def line(values):
            return "| " + " | ".join(map(md, values)) + " |"
        table = "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)]) if rows else empty
        doc = f"# {title}\n\n{label}\n\n## 앱 측정 결과\n\n{table}\n\n## 연구 역할의 결정\n\n{md(decision)}\n\n{scope}\n\n{usage}\n"
        return doc.encode(), "text/markdown", "개발탐색보고서.md"
    def tr(tag, values):
        return "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values) + "</tr>"
    table = ("<div class='scroll'><table><thead>" + tr("th", headers) + "</thead><tbody>"
             + "".join(tr("td", r) for r in rows) + "</tbody></table></div>") if rows else f"<p>{empty}</p>"
    doc = ("<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>{title}</title><style>body{{font:16px/1.6 system-ui;max-width:64rem;margin:auto;padding:1.2rem;color:#173042}}"
           "th,td{padding:.5rem;border-bottom:1px solid #cbd5dc;text-align:left;white-space:nowrap}.scroll{overflow:auto}</style>"
           f"<main><h1>{title}</h1><p>{label}</p><h2>앱 측정 결과</h2>{table}<h2>연구 역할의 결정</h2>"
           f"<p>{escape(decision)}</p><p>{scope}</p><p>{usage}</p></main></html>")
    return doc.encode(), "text/html", "개발탐색보고서.html"
