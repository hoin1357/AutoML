"""Credential-free child: one bounded, development-only run of actual Studio."""

import argparse
from base64 import b64encode
from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout, suppress
from http.cookiejar import CookieJar
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import re
import stat
import sys
from threading import Thread
from time import monotonic, time
from urllib.request import HTTPRedirectHandler, HTTPCookieProcessor, ProxyHandler, Request, build_opener

_SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(_SCRIPT_ROOT), str(_SCRIPT_ROOT.parent / "src")]

from hosted_dot_uci_source import (
    APP_HEADER, APP_ROWS, STUDIO_INPUT_BYTES, STUDIO_INPUT_SHA256, approve_source, file_digest,
)

_GOAL = (
    "UCI Dry Bean의 사진에서 이미 추출된 형태·치수 값으로 콩 품종을 분류하고 싶어요. "
    "이 한 표는 실제 품종이 함께 기록된 관측 자료예요. 분석 단위는 콩 한 알이고 날짜 순서는 없어요. "
    "같은 촬영·수집 조건 안에서 후보 모델을 개발 자료로만 비교해 적합한 범위와 한계를 설명해 주세요. "
    "어떤 열과 학습 방법을 시험할지는 앱의 연구 담당이 근거를 보고 정해 주세요. "
    "이번에는 공식 최종평가나 운영 예측을 하지 않아요."
)
_MAX_CALLS, _MAX_SECONDS, _FINALIZE_SECONDS = 18, 900, 15
_MAX_OFFER_BYTES, _MAX_REPORT_BYTES = 32_768, 4_000_000
_REPORT_DELIVERY_LIMIT = 128 * 1024
_CREDENTIALS = frozenset({
    "GITHUB_TOKEN", "GH_TOKEN", "GITHUB_PAT", "ACTIONS_RUNTIME_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CODEX_ACCESS_TOKEN",
    "CODEX_SESSION_TOKEN", "AZURE_OPENAI_API_KEY",
})


def _runtime_limits():
    if (os.name != "nt" or os.environ.get("HARNESS_KITCHEN_BACKEND") != "windows_guarded"
            or any(value and name.upper() in _CREDENTIALS for name, value in os.environ.items())):
        raise ValueError("A credential-free stock Windows guarded host is required.")
    calls = int(os.environ["AUTOML_HOSTED_MAX_CALLS"])
    expires = int(os.environ["AUTOML_HOSTED_EXPIRES_AT"]) / 1000
    seconds = int(expires - time())
    operator = int(os.environ.get("AUTOML_HOSTED_MAX_OPERATOR_REPLIES", "0"))
    if operator not in {0, 1} or not 1 <= calls <= _MAX_CALLS or not 30 + _FINALIZE_SECONDS <= seconds <= _MAX_SECONDS:
        raise ValueError("The approved one-run limits are missing or invalid.")
    # Leave time to cooperatively cancel/finalize under the carrier's hard deadline.
    return calls, expires - _FINALIZE_SECONDS, seconds - _FINALIZE_SECONDS, operator


def _read_object(path):
    from harness._artifact_io import read_artifact_bytes

    try:
        return json.loads(read_artifact_bytes(path, limit=4_000_000))
    except FileNotFoundError:
        return {}


def _verify_application_input(project):
    meta = _read_object(project / "meta.json")
    profile = meta.get("profile", {})
    warning, = profile.get("warnings", [])
    if (meta.get("provider") != "dot_assisted" or meta.get("search_only") is not True
            or meta.get("public_research") is not False or meta.get("max_tokens") is not None
            or meta.get("model") != "gpt-6.2-astra" or meta.get("effort") != "ultra"
            or profile.get("rows") != APP_ROWS or profile.get("columns") != list(APP_HEADER)
            or "‘Dry_Beans_Dataset’" not in warning
            or file_digest(project / "input.csv", exact_size=STUDIO_INPUT_BYTES) != STUDIO_INPUT_SHA256):
        raise ValueError("Studio import did not preserve the approved workbook view.")


class _NoLocalRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _LocalStudio:
    def __init__(self, origin, launch, project):
        if not origin.startswith("http://127.0.0.1:") or not origin.rsplit(":", 1)[-1].isdecimal():
            raise ValueError("Studio must be available only via loopback.")
        self.origin, self.project = origin, project
        self.browser = build_opener(ProxyHandler({}), _NoLocalRedirect(), HTTPCookieProcessor(CookieJar()))
        self._get("/api/session", post=True, launch=launch)

    def _get(self, path, *, post=False, launch=None, payload=None, raw_payload=None):
        headers = {"x-studio": "1"} if post else {}
        if launch:
            headers["x-launch"] = launch
        raw = b"" if post else None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if raw_payload is not None:
            if not post or payload is not None or type(raw_payload) is not bytes:
                raise ValueError("An exact private Studio reply body is required.")
            headers["Content-Type"] = "application/json"
            raw = raw_payload
        request = Request(self.origin + path, headers=headers, data=raw)
        with self.browser.open(request, timeout=5) as response:
            if response.status != 200 or response.geturl() != self.origin + path:
                raise ValueError("Unexpected Studio HTTP result.")
            return json.loads(response.read(4_000_001))

    def project_status(self):
        return self._get("/api/projects/" + self.project.name)

    def reply_to_offer(self, turn):
        result = self._get("/api/projects/" + self.project.name + "/reply", post=True,
                           payload={"turn": turn, "text": "수락"})
        if result != {"ok": True}:
            raise ValueError("The local Studio did not take the signed offer acceptance.")

    def reply_to_clarification(self, raw):
        result = self._get("/api/projects/" + self.project.name + "/clarification-reply", post=True, raw_payload=raw)
        if result != {"ok": True}:
            raise ValueError("Studio did not acknowledge the exact clarification reply.")

    def cancel(self):
        self._get("/api/projects/" + self.project.name + "/cancel", post=True)


def _current_offer(details, project_id):
    if (details.get("id") != project_id or details.get("status") != "waiting"
            or details.get("offer") is not True or details.get("provider") != "dot_assisted"
            or details.get("search_only") is not True):
        return None
    turn = details.get("turn")
    messages = details.get("messages")
    if type(turn) is not int or turn < 1 or not isinstance(messages, list) or not messages:
        return None
    message = messages[-1]
    if not isinstance(message, dict):
        return None
    text = message.get("text")
    if message.get("role") != "assistant" or not isinstance(text, str) or not text.strip():
        return None
    offer = text.encode("utf-8")
    if len(offer) > _MAX_OFFER_BYTES:
        return None
    return turn, offer, sha256(offer).hexdigest()


class _OperatorOffer:
    """A signed human authorization is distinct from an app LLM turn."""

    def __init__(self, studio, carrier, project, max_replies, deadline, clarification=None):
        self.studio, self.carrier, self.project = studio, carrier, project
        self.clarification = clarification
        self.limit, self.deadline = max_replies, deadline
        self.count = 0
        self.awaiting_user = self.declined = False

    def on_idle(self, should_stop):
        # This callback runs only when there is no in-flight Dot pipe exchange.
        if _read_object(self.project / "state.json").get("status") != "waiting":
            return True
        details = self.studio.project_status()
        if details.get("status") != "waiting":
            return True
        if details.get("offer") is False and self.clarification is not None:
            turn = details.get("turn")
            if type(turn) is not int or turn < 1 or should_stop():
                self.awaiting_user = True
                return False
            if self.clarification.turn is not None:
                if turn == self.clarification.turn:  # successful delivery; wait for the worker to proceed
                    return True
                self.awaiting_user = True
                return False
            self.clarification.deliver(self.carrier, self.studio, observed_turn=turn,
                                       deadline=self.deadline, should_stop=should_stop)
            return True
        scoped = _current_offer(details, self.project.name)
        if scoped is None or self.count >= self.limit or should_stop():
            self.awaiting_user = True
            return False
        turn, offer, digest = scoped
        self.count += 1  # never replay a stale or rejected signed response
        decision = self.carrier.operator_reply(project_id=self.project.name, turn=turn, offer_utf8=offer,
                                               offer_digest=digest, deadline=self.deadline, should_stop=should_stop)
        if decision == "decline":
            self.declined = True
            return False
        if (decision != "accept" or should_stop()
                or _current_offer(self.studio.project_status(), self.project.name) != scoped):
            self.awaiting_user = True
            return False
        self.studio.reply_to_offer(turn)
        return True


_SEARCH_ATTEMPTS = {"reserved", "completed", "failed", "runtime_exhausted"}


def _anchored_candidate_search(directory, entry):
    """Read only the stock referee's anchor + verified Search report, never rows."""
    from harness._artifact_io import require_plain
    from harness.model_lab import referee

    bundle, relative = entry.get("bundle_id"), entry.get("search_run")
    if (not isinstance(bundle, str) or not re.fullmatch(r"candidate-[0-9a-f]{24}", bundle)
            or not isinstance(relative, str)
            or not re.fullmatch(r"search/(?:engine-[0-9]+/)?" + bundle, relative)):
        raise ValueError("Unrecognized Search receipt identity.")
    folder = directory / relative
    if folder.resolve(strict=True) != folder:
        raise ValueError("Indirect Search receipt path.")
    # Bound the only candidate documents that the stock API will read.
    for name in ("manifest.json", "report.json"):
        if not 0 < require_plain(folder / name).st_size <= _MAX_REPORT_BYTES:
            raise ValueError("Unexpected Search receipt size.")
    files, _ = referee._open_run(folder, check_engine=True)
    if files.get("candidate_pipeline.py") != entry.get("source_sha256"):
        raise ValueError("The anchored Search receipt is for another candidate.")
    report = json.loads(referee._snapshot(folder, files, "report.json"))
    if report.get("stage") != "search" or not isinstance(report.get("primary_metric"), str):
        raise ValueError("Only a verified Search report may prove fitting.")
    folds, metric = report.get("folds"), report["primary_metric"]
    if not isinstance(folds, list) or not folds:
        raise ValueError("Search fold receipts are missing.")
    seen = set()
    for fold in folds:
        if not isinstance(fold, dict) or not isinstance(fold.get("metrics"), dict):
            raise ValueError("Invalid Search fold receipt.")
        index, score = fold.get("fold_id"), fold["metrics"].get(metric)
        if (type(index) not in {str, int} or index in seen or type(score) not in {float, int}
                or not isfinite(score)):
            raise ValueError("Unverified measured Search fold.")
        seen.add(index)
    return len(seen)


def _search_evidence(project, pipeline, *, snapshot_deadline=None):
    from harness._artifact_io import ArtifactIntegrityError, read_artifact_bytes

    directory = project / "run" / "07_design_run"
    try:
        journal = _read_object(directory / "orchestration_state.json")
    except (OSError, ValueError, ArtifactIntegrityError):
        return None
    candidates = journal.get("candidates")
    if not isinstance(candidates, list):
        return None
    last = candidates[-1].get("evaluation_status") if candidates and isinstance(candidates[-1], dict) else None
    result = {"completed_search_fits": None, "completed_search_folds": None, "selected_candidate": False,
              "last_search_attempt": last if isinstance(last, str) and last in _SEARCH_ATTEMPTS else "unknown"}
    receipts, folds = set(), 0
    for entry in candidates:
        if not isinstance(entry, dict):
            return result
        if entry.get("evaluation_status") != "completed":
            continue
        if snapshot_deadline is not None and time() >= snapshot_deadline:
            return result
        try:
            measured = _anchored_candidate_search(directory, entry)
        except (OSError, ValueError, TypeError, KeyError, ArtifactIntegrityError):
            return result  # don't turn partial/missing evidence into zero
        bundle = entry["bundle_id"]
        if bundle in receipts:
            return result
        folds += measured
        receipts.add(bundle)
    selected = journal.get("selected_bundle_id")
    design = pipeline.get("stages", {}).get("design_run", {})
    selected_exists = False
    if (isinstance(selected, str) and selected in receipts and selected == design.get("selected_bundle_id")
            and re.fullmatch(r"candidate-[0-9a-f]{24}", selected)):
        bundle = directory / "bundles" / selected
        if bundle.resolve() == bundle:
            try:
                manifest = _read_object(bundle / "bundle_manifest.json")
                source = read_artifact_bytes(bundle / "candidate_pipeline.py", limit=512_000)
                selected_exists = manifest.get("bundle_id") == selected and (
                    manifest.get("source_sha256") == sha256(source).hexdigest()
                )
            except (OSError, ValueError, ArtifactIntegrityError):
                pass
    result.update(
        selected_candidate=selected_exists,
        completed_search_fits=len(receipts),  # completed full-Search candidate evaluations, not inner/repro fits
        completed_search_folds=folds,          # measured candidate-fold receipts; excludes quick screen
    )
    return result


def _report_evidence(project, search):
    from harness._artifact_io import read_artifact_bytes

    payload = read_artifact_bytes(project / "run" / "08_report" / "customer_report.json", limit=_MAX_REPORT_BYTES)
    facts = search or {"selected_candidate": False, "completed_search_fits": None, "completed_search_folds": None}
    return {"report_sha256": sha256(payload).hexdigest(), "report_bytes": len(payload),
            "holdout_scored": False, **{key: facts[key] for key in (
                "selected_candidate", "completed_search_fits", "completed_search_folds")}}


def _report_archive(project, *, status, report_created, evidence):
    """Only opt in to an exact app-produced pair; never rerender or expose paths."""
    if (os.environ.get("AUTOML_HOSTED_REPORT_DELIVERY") != "1" or status != "reported"
            or report_created is not True or not isinstance(evidence, dict)
            or evidence.get("holdout_scored") is not False):
        return None
    size, digest = evidence.get("report_bytes"), evidence.get("report_sha256")
    if (type(size) is not int or not 0 < size <= _REPORT_DELIVERY_LIMIT
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        return None

    from harness._artifact_io import ArtifactIntegrityError, read_artifact_bytes, require_plain

    run = project / "run"
    report = run / "08_report"
    try:
        for folder in (project, run, report):
            if not stat.S_ISDIR(require_plain(folder).st_mode):
                return None
        app_json = read_artifact_bytes(report / "customer_report.json", limit=_REPORT_DELIVERY_LIMIT)
        if len(app_json) != size or sha256(app_json).hexdigest() != digest:
            return None
        app_md = read_artifact_bytes(report / "customer_report.md", limit=_REPORT_DELIVERY_LIMIT)
        # Validate text without altering app bytes, including newline or spacing.
        app_json.decode("utf-8", errors="strict")
        app_md.decode("utf-8", errors="strict")
    except (OSError, ValueError, ArtifactIntegrityError):
        return None
    files = {
        name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw), "base64": b64encode(raw).decode("ascii")}
        for name, raw in (("customer_report.md", app_md), ("customer_report.json", app_json))
    }
    return json.dumps({"version": "hosted-studio-report.v1", "files": files},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


# Stock app order: before a failure receipt can append a customer_report stage.
_PHASES = (
    ("reserve_data", "split"), ("intake", "consultation"), ("build_package", "ontology"),
    ("design_splits", "split"), ("search_eda", "search"), ("design_run", "search"),
    ("customer_report", "report"),
)


def _failure_stage(stages):
    return next((stage for stage, _ in _PHASES if stages.get(stage, {}).get("status") == "failed"), None)


def _static_split_hold(pipeline):
    """Trust only the stock app's exact pre-Search limitation tuple."""
    stages = pipeline.get("stages", {})
    design = stages.get("design_splits", {})
    outcome = "evaluation_criteria_unresolved"
    return (pipeline.get("status") == outcome and design.get("status") == "completed"
            and design.get("outcome") == outcome and design.get("reason_code") == "static_active_date_inputs"
            and pipeline.get("holdout") == {"status": "skipped", "reason": outcome}
            and not ({"search_eda", "design_run"} & stages.keys()))


def _stop_reason(status, *, host, pipeline, search):
    if status == "reported":
        return None
    if host is not None:
        return host
    if status == "stopped" and _static_split_hold(pipeline):
        return "static_active_date_inputs"
    stages = pipeline.get("stages", {})
    design = stages.get("design_run", {})
    if design and (pipeline.get("status") == "runtime_exhausted" or design.get("outcome") == "runtime_exhausted"):
        return "search_runtime_exhausted"
    if design and (pipeline.get("status") == "transport_failed" or design.get("outcome") == "transport_failed"):
        return "search_transport_failed"
    if _failure_stage(stages) == "customer_report":
        return "report_failed"
    if (design.get("status") == "failed" and (search or {}).get("last_search_attempt") == "failed"):
        return "search_candidate_failed"
    if design.get("outcome") == "search_only":
        return "search_complete_no_report"
    return "unknown"


def _verdict(project, *, awaiting_user=False):
    state = _read_object(project / "state.json")
    run = project / "run"
    pipeline = _read_object(run / "pipeline_summary.json")
    stages = pipeline.get("stages", {})
    holdout, holdout_stage = pipeline.get("holdout", {}), stages.get("holdout", {})
    if ((holdout and holdout.get("status") != "skipped") or holdout_stage.get("receipt")
            or holdout_stage.get("evaluation_status") not in {None, "skipped"} or (project / "predictions").exists()
            or (run / "08_report" / "input_template.csv").exists()):
        # This is outside the explicitly approved experiment. Never publish a verdict as a success.
        raise ValueError("Unexpected evaluation or prediction in development-only run.")
    finished_report = (
        pipeline.get("status") == "search_only"
        and stages.get("design_run", {}).get("outcome") == "search_only"
        and stages.get("customer_report", {}).get("status") == "completed"
        and holdout.get("status") == "skipped" and holdout.get("reason") == "disabled"
        and all((run / "08_report" / ("customer_report." + kind)).is_file()
                for kind in ("html", "md", "json"))
    )
    if finished_report:
        from harness._artifact_io import ArtifactIntegrityError

        try:
            report = _read_object(run / "08_report" / "customer_report.json")
            finished_report = (isinstance(report, dict) and report.get("recommendation_code") == "search_only"
                               and report.get("holdout_scored") is False and report.get("deployment_recommendation") is None)
        except (OSError, ValueError, ArtifactIntegrityError):
            finished_report = False
    if finished_report:
        # A durable report can narrowly precede project cancellation. Preserve
        # its actual hash without changing the parent run status to completed.
        run_status = state.get("status")
        return ("reported" if run_status == "completed" else
                "stopped" if run_status in {"running", "cancelled"} else "failed"), True, "report"
    if _static_split_hold(pipeline) and not awaiting_user:
        # A limitation summary can leave a completed customer_report stage,
        # but it never proves that Search fitted a candidate or that a model report exists.
        return "stopped", False, "split"
    failed_stage = _failure_stage(stages)
    phase = (dict(_PHASES)[failed_stage] if failed_stage
             else next((label for stage, label in reversed(_PHASES) if stage in stages), "intake"))
    if awaiting_user:
        return "stopped", False, "awaiting_user"
    status = "stopped" if state.get("status") == "cancelled" else "failed"
    return status, False, phase


_UCI = "uci-dry-bean"
_EIA = "eia-hst-retrospective"
_ACCEL = "uci-accelerometer-development"
_EIA_GOAL = (
    "공개된 EIA HST 과거 기록 안에서 날짜·시각과 당시 기록된 Demand 사이의 관계만 개발 자료로 알아보고 싶어요. "
    "입력은 달력·시각 정보만 써 주세요. 같은 시간의 다른 실측값이나 정정값은 입력으로 사용하지 않아요. "
    "미래 수요나 운영 상황을 예측하거나 공식 평가 점수를 내는 목적이 아니에요."
)

_ACCEL_GOAL = (
    "실험실 팬 한 대의 가속도 기록으로 무엇을 알아볼 수 있는지 이 개발 자료 범위에서 살펴보고 싶어요. "
    "자료는 연속된 51개 설정 구간에서 반복 측정한 진동 기록이에요. "
    "UCI 자료 설명에 따르면 pctid는 실제 RPM 측정값이 아니라 팬 속도의 설정 백분율이고, "
    "wconfid는 실제 고장 진단이 아니라 날개에 무게추를 배치한 세 가지 방식이에요. "
    "관측 시각, 각 값이 사용 가능해진 시각, 개별 장비 식별자, 실제 고장 기록은 확인되지 않았어요. "
    "이 자료가 뒷받침하는 범위와 한계만 설명해 주세요. 새 장비나 미래에 적용하거나 고장을 예측하는 것, "
    "배포와 공식 평가 점수는 이번 범위가 아니에요."
)


def _verify_accelerometer_input(project):
    import hosted_dot_accelerometer_source as accel

    meta = _read_object(project / "meta.json")
    profile = meta.get("profile")
    if (meta.get("provider") != "dot_assisted" or meta.get("search_only") is not True
            or meta.get("public_research") is not False or meta.get("max_tokens") is not None
            or meta.get("model") != "gpt-6.2-astra" or meta.get("effort") != "ultra"
            or meta.get("message") != _ACCEL_GOAL or meta.get("config") != {}
            or meta.get("filename") != accel.CSV_NAME or not isinstance(profile, dict)):
        raise ValueError("Studio did not preserve the approved Accelerometer development scope.")
    accel.verify_intake(profile, project)


def _verify_eia_input(project):
    import csv
    import hosted_dot_eia_source as eia
    from harness.studio_desktop import input_name

    meta = _read_object(project / "meta.json")
    p = meta.get("profile", {})
    table = project / "input.csv"
    if (meta.get("provider") != "dot_assisted" or meta.get("search_only") is not True
            or meta.get("public_research") is not False or meta.get("max_tokens") is not None
            or meta.get("model") != "gpt-6.2-astra" or meta.get("effort") != "ultra"
            or meta.get("message") != _EIA_GOAL or p.get("filename") != eia.CSV_NAME
            or input_name(p) != "input.csv" or p.get("rows") != eia.ROWS or p.get("warnings") != []
            or file_digest(table, exact_size=eia.CSV_BYTES) != eia.CSV_SHA256):
        raise ValueError("Studio import did not preserve the pinned retrospective view and customer scope.")
    with table.open("r", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream, strict=True))
    if len(header) != eia.WIDTH or header != p.get("columns"):
        raise ValueError("Unexpected retrospective table schema.")

def _approved_study(study):
    if study == _UCI:
        return approve_source, _verify_application_input, _GOAL
    if study == _EIA:
        from hosted_dot_eia_source import approve_source as approve_eia
        return approve_eia, _verify_eia_input, _EIA_GOAL
    if study == _ACCEL:
        from hosted_dot_accelerometer_source import approve_source as approve_accel
        return approve_accel, _verify_accelerometer_input, _ACCEL_GOAL
    raise ValueError("No approved hosted study.")

def _run(carrier, source, directory, limits, *, study=_UCI, clarification=None):
    from harness.broker import dot_assisted_transport as mailbox_io
    from harness.broker.hosted_dot_sidecar import supervise
    from harness.studio_dot_assisted import run

    calls, expiry, seconds, operator_limit = limits
    _, verify_input, customer_goal = _approved_study(study)
    ready = Queue(maxsize=1)

    def on_ready(origin, launch, project, mailbox):
        # This runs before the worker can emit its first RoleContext.
        verify_input(project)
        ready.put_nowait((origin, launch, project, mailbox))

    task = Future()

    def execute():
        try:
            task.set_result(run(directory, source, customer_goal, max_calls=calls, max_seconds=seconds, on_ready=on_ready,
                                **({"clarification": clarification} if clarification is not None else {})))
        except BaseException as error:
            task.set_exception(error)

    # The app has its normal cooperative stop and the Windows Job Object. A
    # wedged worker must not prevent the runner emitting already durable facts
    # before the outer carrier's independent hard process deadline.
    Thread(target=execute, daemon=True, name="bounded-studio").start()
    initial_limit = monotonic() + 60
    while True:
        try:
            origin, launch, project, mailbox = ready.get(timeout=.2)
            break
        except Empty:
            if task.done():
                task.result()
                raise RuntimeError("Studio stopped before starting.")
            if monotonic() >= initial_limit or time() >= expiry:
                raise TimeoutError("Studio did not initialize within its one-run bound.")

    studio = _LocalStudio(origin, launch, project)
    del launch
    approval = _OperatorOffer(studio, carrier, project, operator_limit, expiry, clarification=clarification)
    host = None

    def should_stop():
        nonlocal host
        if task.done():
            return True
        if time() >= expiry:
            host = host or "deadline"
            return True
        return False

    # The HTTP binding comes from actual Studio, not a replacement evaluator.
    try:
        if studio.project_status().get("id") != project.name:
            raise ValueError("Unexpected Studio project.")
        summary = supervise(mailbox, carrier, should_stop=should_stop, max_calls=calls, deadline=expiry,
                            on_idle=lambda: approval.on_idle(should_stop))
    finally:
        if not task.done():
            with suppress(OSError, ValueError):
                studio.cancel()
            with suppress(OSError, ValueError):
                mailbox_io.cancel(mailbox)
    if approval.awaiting_user:
        host = host or "await_operator"
    if approval.declined:
        host = host or "operator_declined"
    try:
        task.result(timeout=6)
    except TimeoutError:
        if host is None:
            raise
    pipeline = _read_object(project / "run" / "pipeline_summary.json")
    status, report_created, phase = _verdict(project, awaiting_user=approval.awaiting_user)
    search = _search_evidence(project, pipeline, snapshot_deadline=expiry + _FINALIZE_SECONDS - 3)
    evidence = _report_evidence(project, search) if report_created else None
    if host is not None and status != "reported":
        status = "stopped"
    archive = _report_archive(project, status=status, report_created=report_created, evidence=evidence)
    carrier.finish(calls=summary.calls, status=status, report_created=report_created,
                   phase=phase, official_evaluation=False, evidence=evidence,
                   stop_reason=_stop_reason(status, host=host, pipeline=pipeline, search=search), search=search,
                   **({"report_archive": archive} if archive is not None else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(_UCI, _EIA, _ACCEL), default=_UCI)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    input_pipe, output_pipe = sys.stdin.buffer, sys.stdout.buffer
    # Only the exact sidecar may write the private pipe. Raw errors and app
    # output are not sent to GitHub logs or part of the protocol.
    with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink), redirect_stderr(sink):
        from harness.broker.hosted_dot_sidecar import PipeCarrier

        try:
            limit = int(os.environ.get("AUTOML_HOSTED_MAX_OPERATOR_REPLIES", "0"))
            clarification_cap = int(os.environ.get("AUTOML_HOSTED_MAX_CLARIFICATIONS", "0"))
            carrier = PipeCarrier(input_pipe, output_pipe, max_operator_replies=limit, max_clarifications=clarification_cap)
        except Exception:
            return 2
        try:
            limits = _runtime_limits()
            clarification = None
            if clarification_cap:
                from harness.studio_hosted_clarification_binding import HostedClarificationBinding

                project_id, scope = carrier.read_clarification_init(int(os.environ["AUTOML_HOSTED_EXPIRES_AT"]))
                clarification = HostedClarificationBinding(project_id, scope)
            verifier, _, _ = _approved_study(args.study)
            source = verifier(args.source)
            directory = args.work_dir
            if (not directory.is_absolute() or directory.parent.resolve(strict=True) != directory.parent
                    or os.path.lexists(directory)):
                raise ValueError("Use a new private NTFS Studio folder.")
        except Exception:
            carrier.finish(calls=0, status="failed", report_created=False, phase="startup",
                           official_evaluation=False, stop_reason="startup_failed")
            return 0
        try:
            _run(carrier, source, directory, limits, study=args.study, clarification=clarification)
        except Exception:
            # On an unknown relay failure, do not invent a usage or reply count.
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
