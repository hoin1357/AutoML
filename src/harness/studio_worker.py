"""Run one local Studio project. Only the launch pipe carries provider credentials."""

from dataclasses import replace
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep, time

from ._artifact_io import read_json
from ._resources import plan_resources
from .broker import BrokerError
from .broker.codex_transport import CodexCLITransport
from .broker.transport import (
    OpenAIResponsesTransport, TransportFailure, TransportResult, normalize_transport_result, note_studio_codex,
    observe_attempts, _bounded_dot_search,
)
from .model_lab.kitchen import worker_deadline
from .model_lab.orchestration import DesignBudget
from .model_lab.orchestration.journal import atomic_json
from .model_lab.referee import screen_training_limit
from .model_lab.runtime.common import worker_thread_budget
from .pipeline import _finish_pipeline, run_pipeline
from . import studio_grouped_preview as grouped_preview
from .studio_desktop import input_name
from .studio_parquet import TableResourceError
from .studio_overview import prepare_choice, review_tables, single_file_role


class _Stopped(RuntimeError):
    """A host decision with a safe, user-facing explanation."""

    host_stop = True


class _BudgetExhausted(_Stopped):
    def __init__(self, budget_status):
        self.budget_status = budget_status
        resource = "작업 시간" if budget_status == "runtime_exhausted" else "토큰"
        super().__init__(f"남은 {resource} 한도로 다음 연구 단계를 진행하기 어려워 추가 AI 호출을 중단했어요.")


def _transport(settings):
    model = settings["model"]
    effort = settings.get("effort") or None
    if settings["provider"] == "codex-cli":
        return CodexCLITransport(model, executable=os.environ.get("CODEX_APP_RUNTIME_CLI_PATH") or "codex",
                                 reasoning_effort=effort)
    if settings["provider"] != "openai" or not settings.get("key"):
        raise _Stopped("설정에서 AI 연결을 확인해 주세요.")
    return OpenAIResponsesTransport(model, api_key=settings["key"], timeout_seconds=300,
                                    max_output_tokens=None, reasoning_effort=effort)


class _Session:
    """Adapt pipeline text prompts to the UI and meter every model attempt."""

    derive_observation_fields = True
    semantic_consultation = True

    def __init__(self, project, meta, transport, state, *, allow_brief_effort=True):
        self.project, self.meta, self.state = project, meta, state
        self.transport = transport
        self.effort_policy = meta.get("reasoning_effort_policy")
        if "reasoning_effort_policy" in meta and self.effort_policy not in ("adaptive", "as_selected"):
            raise ValueError("Invalid project reasoning effort policy.")
        # Older projects did not record this decision. Keep their behavior,
        # but do not infer that a newly selected connection was their original policy.
        self.allow_brief_effort = (allow_brief_effort if self.effort_policy is None
                                   else self.effort_policy == "adaptive")
        self.live = transport is not None and transport.live
        self.deadline = None if meta["max_seconds"] is None else monotonic() + meta["max_seconds"]
        self.eda_costs = []
        self.input_overhead = 0
        self.reply_reserve = 2048
        self.first_message = meta["message"]
        self.consultation_hint = None
        self.autonomous_research_intake = (meta.get("autonomous_research_intake") == "v1"
                                           and meta.get("provider") == "dot_assisted")
        self.intake_only_reason = None
        self.observed_calculation = None
        self.intake_custody = None

    def run_spec(self):
        return {**self.transport.run_spec(), "brief_roles": ["ontology_preview", "consultation", "ontology_prediction"]
                if self.allow_brief_effort else [],
                "reasoning_effort_policy": self.effort_policy, "consultation_visuals": True}

    def publish(self, **changes):
        self.state.update(changes)
        atomic_json(self.project / "state.json", self.state)

    def check_cancel(self):
        if (self.project / "cancel").exists():
            raise _Stopped("사용자가 작업을 중단했습니다.")

    def remaining(self):
        self.check_cancel()
        seconds = None if self.deadline is None else self.deadline - monotonic()
        limit = self.meta["max_tokens"]
        tokens = None if limit is None else limit - self.state["tokens"]
        if seconds is not None and seconds <= 0:
            raise _BudgetExhausted("runtime_exhausted")
        if tokens is not None and tokens <= 0:
            raise _BudgetExhausted("token_budget_exhausted")
        if self.state.get("usage_missing") or self.state.get("llm_in_flight"):
            raise _Stopped("AI 제공자의 사용량을 확인하지 못해 중복 호출을 막았습니다.")
        return seconds, tokens

    def wait_before_retry(self, delay):
        """Never sleep through cancellation or knowingly exceed the host deadline."""
        seconds, _ = self.remaining()
        if seconds is not None and delay >= seconds:
            raise _BudgetExhausted("runtime_exhausted")
        while delay > 0:
            interval = min(0.2, delay)
            sleep(interval)
            delay -= interval
            self.remaining()

    def design_budget(self):
        seconds, tokens = self.remaining()
        return DesignBudget(research_mode=self.meta.get("research_mode", "guided"),
                            max_tokens=tokens, max_runtime_seconds=seconds, allow_library_install=False,
                            reserve_finalization=not self.meta.get("search_only", False),
                            search_only=self.meta.get("search_only", False))

    def eda_turns_left(self, remaining):
        """Keep roughly half the post-split budget for design, using observed costs."""
        if not self.eda_costs:
            return remaining
        seconds, tokens = self.remaining()
        for left, spent in zip((seconds, tokens), zip(*self.eda_costs)):
            average = sum(spent) / len(spent)
            if left is not None and average > 0:
                remaining = min(remaining, max(1, int((left - sum(spent)) / (2 * average))))
        return remaining

    def send(self, context):
        seconds, tokens = self.remaining()
        if self.live and tokens is not None:
            # Admission estimate only. Account solely for provider-reported usage.
            # Model design also applies its own stricter byte reservation.
            request_bytes = len(context.schema_json.encode()) + sum(len(s.encode()) for _, s in context.messages)
            prompt_estimate = (request_bytes + 2) // 3
            tokens -= prompt_estimate + self.input_overhead
            # Codex CLI cannot enforce an output cap. Leave room for its reply.
            if tokens < (self.reply_reserve if self.meta.get("provider") == "codex-cli" else 256):
                raise _BudgetExhausted("token_budget_exhausted")
        if context.is_recovery:
            self.publish(recoveries=self.state.get("recoveries", 0) + 1)
        started = monotonic()
        # An automatic session still observes each role's own response limit.
        output_tokens = context.max_output_tokens
        if tokens is not None:
            output_tokens = min(tokens, output_tokens or tokens)
        timeout = context.timeout_seconds
        if seconds is not None:
            timeout = min(seconds, timeout or seconds)
        request = replace(context, timeout_seconds=timeout, max_output_tokens=output_tokens,
                          brief=self.allow_brief_effort and (context.brief or context.role == "consultation"))
        if self.live:
            # One worker owns this state. A kill between reservation and settlement
            # leaves an unequivocal no-resume marker, including during preview.
            self.publish(llm_in_flight=True, llm_calls=self.state.get("llm_calls", 0) + 1,
                         llm_receipt={"role": context.role, "schema": context.schema_name,
                                      "transport_status": "pending"})
        if type(self.transport) is CodexCLITransport and self.meta.get("id") == self.project.name:
            spec = self.transport.run_spec()
            note_studio_codex(self.project.name, spec["model"],
                              request.reasoning_effort(spec["reasoning_effort"], cli=True))
        try:
            result = normalize_transport_result(self.transport.send(request))
        except TimeoutError:
            result = TransportResult("timeout")
        except OSError:
            result = TransportResult("unavailable")
        if self.live:
            self.state["llm_receipt"] = dict(self.state["llm_receipt"], transport_status=result.status,
                                             input_tokens=result.input_tokens, output_tokens=result.output_tokens)
            if None in (result.input_tokens, result.output_tokens):
                self.state["usage_missing"] = True
        if self.live and tokens is not None and result.input_tokens is not None:
            # The CLI adds a sizable system prompt not present in RoleContext.
            # Learn its cost from this session, including cached input tokens.
            self.input_overhead = max(self.input_overhead, result.input_tokens - prompt_estimate)
            self.reply_reserve = max(2048, result.output_tokens or 0)
        used = (result.input_tokens or 0) + (result.output_tokens or 0)
        if context.role == "ontology_search_eda":
            self.eda_costs.append((monotonic() - started, used))
        self.publish(tokens=self.state["tokens"] + used, llm_in_flight=False)
        try:
            self.check_cancel()
            # Do not let a retry loop convert an uncertain charge to zero.
            # Completed-but-unmetered replies cannot authorize a subsequent call.
            if (self.state.get("usage_missing") and result.status != "completed"
                    and context.role not in {"customer_report", "ontology_prediction"}):
                explanation = _error_message(TransportFailure(context.role, result.status), self.project)
                raise _Stopped(explanation + " 사용량을 확인할 수 없어 추가 호출을 중단했습니다.")
        except _Stopped as error:
            error.settled_result = result
            raise
        return result

    def wait_for_reply(self, **changes):
        self.remaining()
        turn = self.state["turn"] + 1
        self.publish(status="waiting", turn=turn, waiting_since=time(), **changes)
        waiting = monotonic()
        reply = self.project / f"reply-{turn}.json"
        while not reply.exists():
            self.check_cancel()
            sleep(0.2)
        self.check_cancel()
        paused = monotonic() - waiting
        if self.deadline is not None:
            self.deadline += paused
        self.publish(status="running", offer=False, waiting_since=None,
                     waited_seconds=self.state.get("waited_seconds", 0) + paused)
        return read_json(reply)

    def overview(self, tables, feedback="", *, confirmed_history=False):
        self.publish(reviewing=True)
        try:
            return review_tables(self, tables, feedback, confirmed_history=confirmed_history)
        finally:
            self.publish(reviewing=False)

    def select_tables(self):
        source = self.meta.get("source_profile") or self.meta["profile"]
        tables = source.get("tables") or [source]
        messages = self.state["messages"]
        if not messages:
            messages.append({"role": "user", "text": self.first_message})
        else:
            self.first_message = "\n".join(m["text"] for m in messages if m["role"] == "user")
        role = single_file_role(source) if len(tables) == 1 else ""
        if role in {"predict", "submission"}:
            raise _Stopped("예측·평가 전용 자료나 제출 양식은 학습에 쓸 수 없습니다. 과거 결과가 기록된 자료를 선택하세요.")
        confirmed = False
        if role == "ambiguous":
            messages.append({"role": "assistant", "text": (
                "파일 이름만으로는 실험 기록인지 평가용 자료인지 알 수 없어요. 이미 결과를 관측했고 학습에 사용해도 되는 "
                "자료라면 ‘과거 기록’이라고 입력해 주세요. 예측·평가 전용이면 ‘중단’이라고 입력해 주세요."
            )})
            text = self.wait_for_reply()["text"]
            messages.append({"role": "user", "text": text})
            if text.strip() != "과거 기록":
                raise _Stopped("학습 가능한 과거 기록으로 확인되지 않았습니다. 예측·평가용 자료는 학습하지 않습니다.")
            confirmed = True
        feedback = ""
        repairing = False
        required_join = False
        while True:
            review = self.overview(tables, feedback, confirmed_history=confirmed)
            if self.autonomous_research_intake:
                if not review:
                    raise _Stopped("AI did not return an accepted research choice; no automatic fallback was used.")
                if review["options"].get("id") and review["options"]["id"] not in tables[0]["ids"]:
                    raise _Stopped("The AI-selected identity column is unavailable; no column was substituted.")
                intent = review["research_intent"]
                self.publish(research_intake={
                    "contract": "autonomous_research_intake.v1", "intent": intent,
                    "reason": review["intent_reason"], "direction": review["direction"],
                    "table_strategy": review["strategy"], "approved_for_fitting": False,
                    "intake_pins_sha256": self.intake_custody.pins_sha256,
                    "first_intent_sha256": review["first_intent_sha256"],
                })
                # The local metadata-only capability permits no row analysis,
                # splitting or training even if prediction was selected. A
                # separately and genuinely approved run may later act on intent.
                self.intake_only_reason = intent
                messages.append({"role": "assistant", "text": review["direction"]})
                if intent == "observed_association" and self.observed_calculation is not None:
                    from .studio_observed_calculation_plan import propose_observed_calculation

                    self.publish(observed_calculation=propose_observed_calculation(
                        self, self.observed_calculation, review, custody=self.intake_custody))
                return
            if review and (review.get("options", {}).get("mode") == "composite" or "composite" in review):
                if self.meta.get("provider") == "dot_assisted":
                    raise _Stopped("Dot 지원 작업은 일반 개발 검증만 지원해요. 복합 평가를 시작하지 않았어요.")
                if repairing or required_join:
                    raise _Stopped("기존 선택을 복합 단위로 바꾸지 않았어요. 별도 프로젝트에서 다시 확인해 주세요.")
                grouped_preview.ask_for_approval(self, review, source)
                return
            if review and review["strategy"] == "clarify":
                messages.append({"role": "assistant", "text": review["direction"] + "\n" + review["question"]})
                text = self.wait_for_reply(review={"roles": review["roles"]})["text"]
                messages.append({"role": "user", "text": text})
                self.first_message += "\n" + text
                feedback = "앞서 물은 내용에 대해 고객이 답했으니 이 목표로 분석 범위를 정한다."
                continue
            required_join = required_join or bool(review and review.get("join_keys"))
            if review and (not required_join or review.get("join_keys")):
                try:
                    profile, config = prepare_choice(self.project, self.meta, review)
                    break
                except TableResourceError:
                    raise
                except ValueError:
                    # No raw exception, filenames or unverified key values go to the model.
                    if repairing and not required_join and len(review["indices"]) > 1:
                        review["indices"] = review["indices"][:1]
                        review["strategy"] = "single"
                        review["direction"] = "자료를 연결할 근거가 부족해 기준 자료로 먼저 살펴볼게요. 나머지는 별도로 보관했어요."
                        try:
                            profile, config = prepare_choice(self.project, self.meta, review)
                            break
                        except TableResourceError:
                            raise
                        except ValueError:
                            pass
            if repairing:
                raise _Stopped("자료의 용도나 검증 기준을 안전하게 정하지 못했어요. 원본은 그대로 보관했어요.")
            repairing = True
            prior = [i + 1 for i in review["indices"]] if review else []
            reason = ("선택한 각 보조 표의 정확한 기준 열과 보조 열 이름, 기준 행 보존 조건을 다시 확인한다. "
                      "보조 표를 조용히 빼거나 단일 표로 바꾸지 않는다." if required_join else
                      "예측·제출 자료를 빼고 기준 표 하나로 single을 다시 정한다. 날짜와 고유 번호 후보를 확인한다.")
            feedback = f"재검토 필요. 직전 후보 {prior}의 구성이나 검증 조건이 맞지 않았다. {reason}"

        self.meta.update(profile=profile, config=config, filename=profile["filename"])
        if source.get("tables"):
            self.meta["selected_indices"] = review["indices"]
            messages.append({"role": "assistant", "text": review["direction"]})
        self.consultation_hint = {"direction": review["direction"], "selected": [i + 1 for i in review["indices"]]}
        atomic_json(self.project / "meta.json", self.meta)
        self.publish(review={"roles": review["roles"]})

    def answer(self, _prompt):
        self.check_cancel()
        messages = self.state["messages"]
        if self.first_message is not None:
            text, self.first_message = self.first_message, None
            if not messages:
                messages.append({"role": "user", "text": text})
        else:
            self.remaining()
            # Read the recorded action rather than inferring consent from rendered prose.
            saved = self.project / "run" / "02_consultation"
            question = read_json(saved / "transcript.json")[-1]["text"]
            last = read_json(saved / "consultation_receipt.json")["calls"][-1]["envelope"]
            offer = last["action"] == "propose_scope_adjustment"
            messages.append({"role": "assistant", "text": question})
            text = self.wait_for_reply(offer=offer)["text"]
            messages.append({"role": "user", "text": text})
        self.publish(status="running", offer=False)
        return text


def _error_message(error, project):
    if isinstance(error, (_Stopped, TableResourceError)):
        return str(error)
    if (project / grouped_preview.INTENT).exists() or type(error).__name__ == "CompositeContractError":
        return ("복합 단위의 승인 내용, 원본 또는 기존 등록이 일치하지 않아 미리보기를 중단했어요. "
                "다른 기준으로 나누거나 점수를 내지 않았어요.")
    status = getattr(error, "transport_status", None)
    if status:
        return {
            "not_configured": "AI 인증에 실패했습니다. 연결 설정과 모델 권한을 확인해 주세요.",
            "quota_exceeded": "API 사용 한도나 잔액을 확인해 주세요.",
            "usage_unconfirmed": "AI 응답은 받았지만 사용량을 확인할 수 없어 해당 연구 작업을 실행하지 않았어요.",
            "rate_limited": "AI 요청이 일시적으로 제한됐습니다. 잠시 후 다시 시도해 주세요.",
            "timeout": "AI 응답 대기 시간이 초과됐습니다. 연결 상태를 확인해 주세요.",
            "unsupported": "현재 환경에서 선택한 모델이나 연결 방식을 사용할 수 없습니다.",
            "rejected": "AI 요청이 거절됐습니다. 선택한 모델과 추론 설정을 확인해 주세요.",
        }.get(status, "AI 응답을 받지 못했습니다. 연결 설정을 확인해 주세요.")
    if isinstance(error, BrokerError):
        if error.reason == "no_role_visible_columns":
            return "안전하게 전달할 수 있는 열 이름이 없어 상담을 시작하지 못했어요. 원본은 그대로 보관했어요."
        if error.reason == "required_role_column_omitted":
            return "필수 결과나 입력에 사용한 열 이름을 안전하게 전달할 수 없어 연구를 보류했어요. 임의로 다른 열을 쓰지 않았어요."
        if error.reason == "no_eligible_inputs":
            return "예측 시점에 사용할 수 있는 입력을 확인하지 못했어요. 결과가 나온 뒤의 값은 학습에서 제외했어요."
        if (project / "run/02_consultation/design_agreement.json").exists():
            return "AI가 제안한 자료 관계나 사용 시점을 검증하지 못해 연구를 중단했어요."
        return "AI가 상담 제안을 완성하지 못했어요. 지금까지 주신 답변은 프로젝트에 저장했어요."
    if isinstance(error, MemoryError):
        return "현재 단계에 필요한 메모리가 부족해요. 다른 작업을 종료하거나 입력 열을 줄여 다시 시도하세요."
    if isinstance(error, OSError):
        return "파일을 처리하지 못했습니다. 저장 공간과 폴더 권한을 확인해 주세요."
    if str(error).startswith(("This holdout already has a different preregistered", "This holdout has already been claimed",
                              "Revalidated study differs", "Registered split plan differs")):
        return ("이 자료에 등록된 평가 조건이 달라졌거나 독립 검증이 이미 시작됐어요. "
                "이전 연구의 평가 기록을 보호하기 위해 새 실험을 시작하지 않았어요.")
    if str(error).startswith("Split design failed after"):
        return "검증 가능한 평가 구간을 정하지 못했습니다. 날짜 범위와 그룹별 자료 건수를 확인해 주세요."
    if not (project / "run" / "05_splits" / "data_partition.json").exists():
        return "평가 자료를 분리하지 못했습니다. 날짜·식별자·결과 확정 시점과 자료 건수를 확인해 주세요."
    return "연구를 마치지 못했습니다. 진행 단계와 입력 자료의 구조를 확인해 주세요."


def _report_interruption(project, state, error):
    """Give an interrupted Studio run a receipt without inventing scores or approval."""
    from .reporting.customer_report import CustomerFeedbackReport

    output = project / "run"
    path = output / "pipeline_summary.json"
    if not path.is_file() or (output / "08_report").exists():
        return
    summary = read_json(path)
    if summary.get("status") != "failed" or "holdout" in summary["stages"]:
        return  # Never replace an official evaluation or its reporting outcome.
    labels = {"reserve_data": "평가 자료 분리", "intake": "상담", "build_package": "연구 조건 정리",
              "design_splits": "검증 방법 설계", "search_eda": "데이터 탐색", "design_run": "모델 실험"}
    if (output / "03_ontology").is_dir():
        labels["intake"] = "데이터 구조 분석"
    stopped = next((key for key, step in summary["stages"].items() if step["status"] == "failed"), None)
    if stopped not in labels:
        return
    status = error.budget_status if isinstance(error, _BudgetExhausted) else "failed"
    code = "research_budget_exhausted" if status != "failed" else "failed"
    facts = {"멈춘 단계": labels[stopped], "확인된 토큰 사용량": f"{state['tokens']:,}개"}
    if state.get("recoveries"):
        facts["자동 복구 시도"] = f"{state['recoveries']}회"
    report = CustomerFeedbackReport(
        report_title="연구 진행 내역", service_name="AutoML Studio", recommendation_code=code,
        recommendation_headline="독립 평가 전 중단", holdout_scored=False,
        official_model_name="확정 전", strongest_rule_name="확정 전", primary_metric_name="평가 전",
        evaluation_window_summary="독립 평가 전 중단", timestamp_tier="not_applicable",
        timestamp_notice="검증 미완료", consultation_summary=facts, limitations=[state["error"]],
    )
    summary.update(holdout={"status": "skipped", "reason": status}, deployment_recommendation=None)
    _finish_pipeline(output, summary, status, lambda: report, False)


def review_completed_prediction(project, settings):
    """Review an older report without reopening training, confirmation or scoring."""
    from tempfile import TemporaryDirectory
    from ._artifact_io import read_artifact_bytes, require_plain
    from ._llm_usage import settled_usage
    from .pipeline import _stage
    from .reporting.customer_report import CustomerFeedbackReport, render_and_export_customer_report
    from .service_ontology.prediction_review import review_prediction

    output = project / "run"
    directory = output / "08_report"
    for path in (output, directory):
        require_plain(path)
    summary = read_json(output / "pipeline_summary.json")
    state = read_json(project / "state.json")
    meta = read_json(project / "meta.json")
    if (state["status"] != "completed" or summary["status"] != "pending_operations"
            or summary.get("prediction_review") or settings["provider"] != meta["provider"]
            or settings["model"] != meta["model"] or summary["llm_usage"]["total"]["known_tokens"] != state["tokens"]):
        raise ValueError("This project cannot be reviewed.")
    ledger = output / "llm_attempts.jsonl"
    attempts = [json.loads(line) for line in read_artifact_bytes(ledger).splitlines()] if ledger.exists() else []
    if not settled_usage(state, attempts) or len(attempts) != summary["llm_usage"]["total"]["calls"]:
        raise ValueError("Cannot review with unconfirmed AI usage.")
    state["llm_calls"] = len(attempts)
    report = CustomerFeedbackReport.model_validate(read_json(directory / "customer_report.json"))
    session = _Session(project, meta, _transport({**settings, "effort": meta.get("effort", "")}), state,
                       allow_brief_effort=settings.get("allow_brief_effort", True))
    if session.deadline is not None:
        session.deadline -= max(0, state["ended"] - state["started"] - state.get("waited_seconds", 0))
    session.remaining()
    with TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp)
        with _stage(summary, "prediction_review", directory) as step:
            step["outcome"] = review_prediction(session, output, summary, report, staged)
            review = summary.pop("prediction_review", None)
        if not review:
            raise ValueError("Prediction review unavailable.")
        render_and_export_customer_report(report, html_path=staged / "customer_report.html",
                                          md_path=staged / "customer_report.md",
                                          json_path=staged / "customer_report.json")
        for path in staged.iterdir():
            path.replace(directory / path.name)
        if report.prediction_template:
            step["input_template"] = report.prediction_template
        summary["prediction_review"] = review
        atomic_json(output / "pipeline_summary.json", summary)


class _DotSearchSession(_Session):
    """Approved invocation count and wall deadline, not provider billing evidence."""

    def __init__(self, project, meta, transport, state):
        super().__init__(project, meta, transport, state, allow_brief_effort=False)
        self.hard_deadline = self.deadline

    def check_cancel(self):
        super().check_cancel()
        if monotonic() >= self.hard_deadline:
            raise _BudgetExhausted("runtime_exhausted")

    def remaining(self):
        self.check_cancel()
        if self.state.get("llm_in_flight"):
            raise _Stopped("처리 중인 Dot 요청이 있어 두 번째 요청을 열지 않았어요.")
        return self.hard_deadline - monotonic(), None

    def send(self, context):
        if self.state.get("llm_calls", 0) >= self.meta["dot_max_calls"]:
            raise _Stopped("승인된 Dot 요청 횟수에 도달했어요. 추가 호출을 열지 않았어요.")
        custody = self.intake_custody
        if custody is not None and not custody.current():
            raise _Stopped("The frozen input, schema, build or metadata permission changed.")
        result = super().send(context)
        if custody is not None and not custody.current():
            error = _Stopped("The frozen intake scope changed before the reply was received.")
            error.settled_result = result
            raise error
        if result.status != "completed":
            error = _Stopped("Dot 응답을 확인하지 못했어요. 자동 재호출하지 않았어요.")
            error.settled_result = result
            raise error
        return result


def _validate_dot_search(project, meta, settings, prior_intake, transport):
    from .broker.dot_assisted_transport import DotAssistedTransport

    if (type(transport) is not DotAssistedTransport or prior_intake is not None
            or settings.get("provider") != "dot_assisted" or meta.get("provider") != "dot_assisted"
            or meta.get("id") != project.name or meta.get("model") != "gpt-6.2-astra" or meta.get("effort") != "ultra"
            or meta.get("reasoning_effort_policy") != "as_selected" or meta.get("search_only") is not True
            or meta.get("public_research") is not False or meta.get("max_tokens") is not None
            or meta.get("input_price") is not None or meta.get("output_price") is not None
            or type(meta.get("max_seconds")) is not int or not 1 <= meta["max_seconds"] <= 3_600
            or type(meta.get("dot_max_calls")) is not int or not 1 <= meta["dot_max_calls"] <= 24
            or any((project / name).exists() for name in ("run", "state.json", "restart.pending.json",
                                                        grouped_preview.INTENT, grouped_preview.BOUND,
                                                        grouped_preview.FROZEN))):
        raise ValueError("Dot 지원은 별도로 승인된 새 개발용 작업에서만 실행할 수 있어요.")
    mailbox = transport.initial_state()
    if (mailbox.get("project_id") != project.name or mailbox.get("max_calls") != meta["dot_max_calls"]
            or mailbox.get("max_seconds") != meta["max_seconds"] or mailbox.get("calls") != 0
            or mailbox.get("active") is not None or mailbox.get("cancel_path") != str(project / "cancel")):
        raise ValueError("Dot 요청 승인과 현재 Studio 작업이 일치하지 않아요.")


def run(project, settings, *, prior_intake=None, dot_transport=None, _synthetic_development_cv=None,
        _observed_calculation=None, _intake_transmission=None, _intake_origin_meta_sha256=None):
    if _observed_calculation is not None:
        from .studio_observed_calculation_plan import ObservedCalculationCapability

        if (type(_observed_calculation) is not ObservedCalculationCapability or dot_transport is None
                or prior_intake is not None or _synthetic_development_cv is not None
                or read_json(project / "meta.json").get("autonomous_research_intake") != "v1"
                or _intake_transmission is None):
            raise PermissionError("observed_calculation_host_only")
    if _synthetic_development_cv is not None:
        if prior_intake is not None or dot_transport is not None:
            raise PermissionError("synthetic_cv_host_only")
        from .studio_development_cv_bridge import run_synthetic_development_cv

        return run_synthetic_development_cv(project, settings, _synthetic_development_cv)
    if dot_transport is not None:
        _validate_dot_search(project, read_json(project / "meta.json"), settings, prior_intake, dot_transport)
    state = dict(status="running", messages=[], turn=0, offer=False, tokens=0, waited_seconds=0,
                 error="", started=time(), ended=None)
    if prior_intake:
        state.update(prior_intake["progress"])
    if settings.get("generation"):
        state["generation"] = settings["generation"]
    atomic_json(project / "state.json", state)
    try:
        meta = read_json(project / "meta.json")
        session = (_DotSearchSession(project, meta, dot_transport, state) if dot_transport is not None
                   else _Session(project, meta, _transport(settings), state,
                                 allow_brief_effort=settings.get("allow_brief_effort", True)))
        session.observed_calculation = _observed_calculation
        if (session.autonomous_research_intake != (_intake_transmission is not None)
                or session.autonomous_research_intake != (_intake_origin_meta_sha256 is not None)):
            raise PermissionError("autonomous_intake_marker_or_host_scope_changed")
        if session.autonomous_research_intake:
            from .studio_intake_custody import seal_intake

            def current_catalog():
                if _observed_calculation is None:
                    return None
                from .studio_observed_calculation_plan import observed_catalog_sha256

                return observed_catalog_sha256(_observed_calculation)

            session.intake_custody = seal_intake(project, settings.get("generation"), _intake_transmission,
                                                current_catalog_sha256=current_catalog,
                                                origin_meta_sha256=_intake_origin_meta_sha256)
            if not meta.get("profile", {}).get("columns"):
                raise PermissionError("Missing admitted source schema; fallback is disabled.")
        session.check_cancel()
        # Classify before partitioning and include these calls in the intake budget.
        intake_attempts = []
        # A previously selected composite study cannot enter legacy resume or run a new overview.
        # An interrupted consent can never be inferred from an old conversation or generic 'yes'.
        if any((project / marker).exists() for marker in (grouped_preview.INTENT, grouped_preview.BOUND, grouped_preview.FROZEN)):
            raise _Stopped("이 미리보기의 승인 기록은 보존돼 있어요. 새 분할이나 평가로 재개하지 않아요.")
        if prior_intake:
            if session.live:
                state["llm_calls"] = len(prior_intake["attempts"])
            session.consultation_prefix = prior_intake["prefix"]
            session.first_message = None
            intake_attempts = prior_intake["attempts"]
            if session.deadline is not None:
                session.deadline -= max(0, time() - state["started"] - state["waited_seconds"])
            session.remaining()
        elif meta.get("source_profile") or meta.get("profile", {}).get("columns"):
            with observe_attempts(lambda *attempt: intake_attempts.append(attempt)):
                session.select_tables()
            if session.intake_only_reason:
                session.publish(status="completed", ended=time(), offer=False,
                                intake_only=True, intake_stop_reason=session.intake_only_reason)
                return 0
            session.remaining()
        if (project / grouped_preview.INTENT).exists():
            grouped_preview.complete_preview(session, intake_attempts)
            session.publish(status="completed", ended=time(), offer=False)
            return 0
        profile = meta.get("profile", {})
        data = project / input_name(profile)
        plan = plan_resources(profile.get("rows", 0), len(profile.get("columns", ())),
                              size_bytes=data.stat().st_size)
        public_research = meta.get("public_research") is True
        # Keep trial budgets constant across candidates in this run.
        if any(event["reason"] == "memory" for event in state.get("worker_recoveries", [])):
            # Reduce simultaneous allocations. The final training and evaluation rows stay fixed.
            plan = replace(plan, threads=1, screen_rows=min(plan.screen_rows, plan.batch_rows))
        with (worker_thread_budget(plan.threads), screen_training_limit(plan.screen_rows),
              worker_deadline(lambda: session.hard_deadline if dot_transport is not None else session.deadline),
              _bounded_dot_search(session) if dot_transport is not None else nullcontext()):
            summary = run_pipeline(
                data=data, output_dir=project / "run", config=meta.get("config"),
                customer_client=session.answer, service_client=session,
                design_budget=session.design_budget, no_public_data=not public_research,
                evaluate_holdout=dot_transport is None and not meta.get("search_only", False), llm_owned_research=True,
                ontology_options={"public_research": public_research},
                intake_attempts=intake_attempts, max_consultation_turns=None,
                dated_candidate_columns=tuple(profile.get("dates") or ()),
            )
        session.check_cancel()
        if summary["status"] == "transport_failed":
            raise TransportFailure("design_run", summary["stages"]["design_run"].get("transport_status", "unavailable"))
        if summary["status"] in ("runtime_exhausted", "token_budget_exhausted"):
            raise _BudgetExhausted(summary["status"])
        if summary["status"] == "failed":
            session.remaining()
            raise _Stopped("모델 연구 중 실행 문제가 발생했습니다. 진행 단계와 보고서를 확인해 주세요.")
        state["status"] = "completed"
    except Exception as error:
        # Keep actionable diagnostics without retaining data, request text, paths or keys.
        import traceback
        state["diagnostic"] = dict(kind=type(error).__name__, code=getattr(error, "winerror", None),
                                   frames=[f"{Path(f.filename).name}:{f.lineno}"
                                           for f in traceback.extract_tb(error.__traceback__)[-8:]])
        if isinstance(error, MemoryError) or getattr(error, "memory_exhausted", False):
            # NumPy and other allocators use subclasses with their own names.
            state["diagnostic"]["memory_exhausted"] = True
        if isinstance(error, BrokerError):
            state["diagnostic"].update(code=error.code, reason=error.reason)
        cancelled = (project / "cancel").exists()
        state.update(status="cancelled" if cancelled else "failed",
                     error="" if cancelled else _error_message(error, project))
        if not cancelled and not (project / grouped_preview.INTENT).exists():
            try:
                _report_interruption(project, state, error)
            except Exception as report_error:
                # Reporting must not mask the original failure, including disk exhaustion.
                state["diagnostic"]["report_error"] = type(report_error).__name__
    state.update(ended=time(), offer=False)
    atomic_json(project / "state.json", state)
    return 1 if state["status"] == "failed" else 0


if __name__ == "__main__":
    from .studio_lifecycle import check_worker

    project = Path(sys.argv[1])
    line = sys.stdin.buffer.readline()
    if not line.endswith(b"\n"):
        raise SystemExit(1)
    settings = json.loads(line)
    check_worker(project, settings.get("generation"))
    raise SystemExit(run(project, settings, prior_intake=settings.pop("prior_intake", None)))
