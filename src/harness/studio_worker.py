"""Run one local Studio project. Only the launch pipe carries provider credentials."""

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic, sleep, time

from ._artifact_io import read_json
from ._resources import plan_resources
from .broker import BrokerError
from .broker.codex_transport import CodexCLITransport
from .broker.dot_transport import DotDevMailboxTransport
from .broker.transport import (
    DotDevRuntimeSession, OpenAIResponsesTransport, TransportFailure, TransportResult, normalize_transport_result, note_studio_codex,
    observe_attempts,
)
from .model_lab.declarative_limits import MAX_DATA_BYTES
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
        resource = {"runtime_exhausted": "작업 시간",
                    "research_budget_exhausted": "연구 호출 수"}.get(budget_status, "토큰")
        super().__init__(f"남은 {resource} 한도로 다음 연구 단계를 진행하기 어려워 추가 AI 호출을 중단했어요.")


def _transport(settings, *, project=None, meta=None):
    model = settings["model"]
    effort = settings.get("effort") or None
    if settings["provider"] == "dot-dev-mailbox":
        limits = (meta or {}).get("dot_dev") or {}
        if (project is None or meta is None or os.environ.get("HARNESS_STUDIO_DOT_DEV_MAILBOX") != "1"
                or settings.get("dev_only") is not True or meta.get("dev_only") is not True
                or meta.get("search_only") is not True or meta.get("public_research") is not False
                or meta.get("max_tokens") is not None or settings.get("key")
                or meta.get("provider") != "dot-dev-mailbox" or meta.get("model") != model
                or meta.get("effort") != effort or meta.get("reasoning_effort_policy") != "as_selected"
                or meta.get("max_seconds") != settings.get("max_seconds")
                or limits.get("provider") != "dot-dev-mailbox" or limits.get("model") != model
                or limits.get("effort") != effort
                or limits.get("max_calls") != settings.get("max_calls")
                or limits.get("max_response_bytes") != settings.get("max_response_bytes")
                or limits.get("execution_kind", "kitchen") != settings.get("execution_kind", "kitchen")
                or meta.get("execution_kind", "kitchen") != settings.get("execution_kind", "kitchen")
                or settings.get("execution_kind", "kitchen") not in ("kitchen", "trusted_declarative_dev")):
            raise _Stopped("명시된 DEV 전용 Dot 연결과 연구 한도를 확인해 주세요.")
        return DotDevMailboxTransport(project / "dot-dev-mailbox", model=model, reasoning_effort=effort,
            dev_only=True, max_calls=settings["max_calls"], max_seconds=settings["max_seconds"],
            max_response_bytes=settings["max_response_bytes"], cancelled=lambda: (project / "cancel").exists(),
            execution_kind=settings.get("execution_kind", "kitchen"))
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
            if review and (review.get("options", {}).get("mode") == "composite" or "composite" in review):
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


class _DotDevSession(_Session, DotDevRuntimeSession):
    """Bounded unmetered relay, visibly separate from ordinary metered providers.

    No attempt to settle an unknown cost. The integer `tokens` remains only
    the known-provider subtotal for the existing Studio/report interface; the
    actual total and cost stay null. Only this session may continue after a
    schema-valid response with unknown usage, under its call-count budget.
    """

    def __init__(self, project, meta, transport, state):
        if (type(transport) is not DotDevMailboxTransport or meta.get("dev_only") is not True
                or meta.get("search_only") is not True or meta.get("max_tokens") is not None
                or meta.get("reasoning_effort_policy") != "as_selected"):
            raise ValueError("Invalid DEV-only Dot session.")
        super().__init__(project, meta, transport, state, allow_brief_effort=False)
        self.deadline = monotonic() + min(self.transport.remaining_seconds, meta["max_seconds"])
        self.publish(dev_only=True, provider_verified=False, usage_missing=True,
                     usage_accounting="unknown", unknown_usage_calls=0, total_tokens=None,
                     known_provider_tokens=0, provider_cost=None, dev_calls_remaining=transport.remaining_calls)

    def remaining(self):
        self.check_cancel()
        seconds = min(self.deadline - monotonic(), self.transport.remaining_seconds)
        if seconds <= 0:
            raise _BudgetExhausted("runtime_exhausted")
        if self.state.get("llm_in_flight"):
            raise _Stopped("미확정 Dot 호출이 남아 있어 추가 호출을 중단했습니다.")
        return seconds, None

    def design_budget(self):
        seconds, _ = self.remaining()
        return DesignBudget(research_mode=self.meta.get("research_mode", "guided"),
                            max_turns=self.transport.remaining_calls, max_tokens=None,
                            max_runtime_seconds=seconds, allow_library_install=False,
                            reserve_finalization=False, search_only=True)

    def send(self, context):
        seconds, _ = self.remaining()
        if self.transport.remaining_calls <= 0:
            raise _Stopped("DEV 전용 Dot 호출 수 한도에 도달했습니다.")
        if context.is_recovery:
            self.publish(recoveries=self.state.get("recoveries", 0) + 1)
        request = replace(context, brief=False, timeout_seconds=min(seconds, context.timeout_seconds or seconds))
        self.publish(llm_in_flight=True, llm_calls=self.state.get("llm_calls", 0) + 1,
                     llm_receipt={"role": context.role, "schema": context.schema_name,
                                  "transport_status": "pending", "provider_verified": False,
                                  "input_tokens": None, "output_tokens": None, "cost": None})
        # The concrete transport reserves before publishing and enforces a hard
        # wall deadline. Unknown/failed relay outcomes cannot become successes.
        result = normalize_transport_result(self.transport.send(request))
        self.publish(llm_in_flight=False, usage_missing=True, total_tokens=None, provider_cost=None,
            unknown_usage_calls=self.state.get("unknown_usage_calls", 0) + 1,
            dev_calls_remaining=self.transport.remaining_calls,
            llm_receipt={**self.state["llm_receipt"], "transport_status": result.status})
        self.check_cancel()
        if result.status != "completed":
            error = _Stopped("DEV 전용 Dot 응답을 확인하지 못해 추가 호출을 중단했습니다.")
            error.settled_result = result
            raise error
        return result

    def wait_for_reply(self, **changes):
        self.remaining()
        turn = self.state["turn"] + 1
        self.publish(status="waiting", turn=turn, waiting_since=time(), **changes)
        waiting = monotonic()
        reply = self.project / f"reply-{turn}.json"
        while not reply.exists():
            self.remaining()  # DEV wall-clock limit includes customer pauses.
            sleep(0.2)
        self.remaining()
        self.publish(status="running", offer=False, waiting_since=None,
                     waited_seconds=self.state.get("waited_seconds", 0) + monotonic() - waiting)
        return read_json(reply)



class _AssessmentSession(_Session):
    """Studio's prospective assessment dialogue with an exact host claim.

    Unlike DEV, final authority is never inferred from the relay or state.
    The host-owned worker and later evaluator may use the role evidence only
    under their separate verified bindings. Unknown provider usage stays null.
    """
    consultation_prefix = None

    def __init__(self, project, meta, transport, state):
        from .broker.dot_assessment_transport import DotAssessmentResearchTransport
        if (type(transport) is not DotAssessmentResearchTransport
                or meta.get("assessment_mode") is not True
                or meta.get("execution_kind") != "trusted_declarative_assessment"
                or meta.get("provider") != "dot-assessment-research-mailbox"
                or meta.get("reasoning_effort_policy") != "as_selected"
                or meta.get("max_tokens") is not None):
            raise ValueError("Invalid assessment research session.")
        # Inherit only common bounded wall-clock behavior; never mark an
        # assessment as DEV-only or use the legacy unmetered model guard.
        _Session.__init__(self, project, {**meta, "max_tokens": None}, transport, state, allow_brief_effort=False)
        self.deadline = monotonic() + min(self.transport.remaining_seconds, meta["max_seconds"])
        self.publish(provider_verified=False, usage_missing=True, usage_accounting="unknown",
                     unknown_usage_calls=meta.get("combined_admission_calls", 0),
                     llm_calls=meta.get("combined_admission_calls", 0), total_tokens=None, known_provider_tokens=0,
                     provider_cost=None, assessment_calls_remaining=transport.remaining_calls)

    def remaining(self):
        self.check_cancel()
        seconds = min(self.deadline - monotonic(), self.transport.remaining_seconds)
        if seconds <= 0:
            raise _BudgetExhausted("runtime_exhausted")
        if self.state.get("llm_in_flight"):
            raise _Stopped("미확정 평가 연구 호출이 남아 있습니다.")
        return seconds, None

    def design_budget(self):
        seconds, _ = self.remaining()
        return DesignBudget(research_mode=self.meta.get("research_mode", "guided"),
            max_turns=self.transport.remaining_calls, max_tokens=None, max_runtime_seconds=seconds,
            allow_library_install=False, reserve_finalization=False, search_only=True)

    def send(self, context):
        # Stock intake broker observes this call. Model design and final
        # choice use the explicit prospective research-attempt path, not the
        # stock model_design guard. Exactly the selected model/effort and
        # rendered messages pass through the concrete transport.
        seconds, _ = self.remaining()
        if not self.transport.remaining_calls:
            raise _BudgetExhausted("research_budget_exhausted")
        if context.is_recovery:
            self.publish(recoveries=self.state.get("recoveries", 0) + 1)
        request = replace(context, brief=False, timeout_seconds=min(seconds, context.timeout_seconds or seconds))
        self.publish(llm_in_flight=True,
            llm_receipt={"role": context.role, "schema": context.schema_name,
                         "transport_status": "pending", "provider_verified": False,
                         "input_tokens": None, "output_tokens": None, "cost": None})
        result = normalize_transport_result(self.transport.send(request))
        self.sync_usage(llm_in_flight=False,
                        llm_receipt={**self.state["llm_receipt"], "transport_status": result.status})
        self.check_cancel()
        if result.status != "completed":
            self.publish(assessment_status="transport_failed", assessment_reason="transport_failed")
            error = _Stopped("평가 연구 응답을 확인하지 못해 추가 호출을 중단했습니다.")
            error.settled_result = result
            raise error
        return result

    def sync_usage(self, **changes):
        # Direct prospective split/Search/model-choice calls use the same
        # mailbox and share its finite reservation count. remaining_calls can
        # become zero on expiry/error, so never infer call count from it.
        calls = self.meta.get("combined_admission_calls", 0) + self.transport._calls
        self.publish(llm_calls=calls, unknown_usage_calls=calls, usage_missing=True,
            usage_accounting="unknown", total_tokens=None, known_provider_tokens=0,
            provider_cost=None, assessment_calls_remaining=self.transport.remaining_calls, **changes)

    def answer(self, _prompt):
        from . import studio_lifecycle as lifecycle
        self.check_cancel()
        if self.first_message is not None:
            # The exact authorized initial goal, never synthetic acceptance.
            text, self.first_message = self.first_message, None
            return text
        self.remaining()
        turn = self.state["turn"] + 1
        generation = self.state["generation"]
        card = lifecycle.assessment_card(self.project, generation, turn)
        self.publish(status="waiting", turn=turn, waiting_since=time(),
                     offer=card["kind"] == "scope_offer", assessment_card_sha256=card["card_sha256"])
        waiting = monotonic()
        reply_path = lifecycle.assessment_reply_path(self.project, generation, turn)
        while not reply_path.exists():
            self.remaining()  # wall-clock bound includes customer deliberation
            sleep(0.2)
        self.remaining()
        received = read_json(reply_path)
        current = lifecycle.assessment_card(self.project, generation, turn)
        if (current != card or type(received) is not dict
                or received != lifecycle.assessment_reply_record(card, received.get("text"))):
            raise _Stopped("상담 답변과 표시된 제안이 일치하지 않습니다.")
        self.publish(status="running", offer=False, waiting_since=None, assessment_card_sha256=None,
                     waited_seconds=self.state.get("waited_seconds", 0) + monotonic() - waiting)
        return received["text"]



# These names identify app-owned execution phases only, not role content.
_ASSESSMENT_FAILURE_STAGES = frozenset({
    "bootstrap", "intake_preflight", "reserve_development", "consultation_ontology",
    "consultation", "ontology", "design_package", "final_split_plan", "search", "freeze",
    "confirmation", "prefinal", "holdout", "publication", "unknown",
})

_ASSESSMENT_STAGE_LABELS = {
    "bootstrap": "실행 준비", "intake_preflight": "입력 검증", "reserve_development": "개발 자료 등록",
    "consultation_ontology": "상담·온톨로지", "consultation": "상담", "ontology": "온톨로지",
    "design_package": "설계 자료 구성", "final_split_plan": "평가 계획 설계", "search": "모델 탐색",
    "freeze": "모델 동결 선택", "confirmation": "Confirmation 평가", "prefinal": "최종 평가 결정",
    "holdout": "최종 평가", "publication": "결과 발행",
}

# A stopped research decision and an unexpected technical exception are
# distinct. Only static app-owned labels may be projected. They are NOT
# evidence of scoring or permission to restart a consumed run.
_RESEARCH_STAGES = frozenset({"consultation_ontology", "consultation", "ontology", "design_package",
                             "final_split_plan", "search", "freeze", "prefinal"})
_ASSESSMENT_STOP_STAGES = {
    "evaluation_criteria_unresolved": frozenset({"final_split_plan"}),
    "research_budget_exhausted": _RESEARCH_STAGES,
    "runtime_exhausted": _RESEARCH_STAGES,
    "transport_failed": _RESEARCH_STAGES,
    "blocked_needs_data": frozenset({"consultation_ontology"}),
    "declined": frozenset({"consultation_ontology"}),
    "rule_first": frozenset({"consultation_ontology"}),
    "search_only": frozenset({"search"}),
    "needs_enrichment": frozenset({"search"}),
    "hold": frozenset({"freeze", "prefinal"}),
    "report": frozenset({"freeze", "prefinal"}),
    "invalid_freeze_choice": frozenset({"freeze"}),
    "separate_study": frozenset({"freeze", "prefinal"}),
}
_ASSESSMENT_STOP_REASONS = {
    "evaluation_criteria_unresolved": frozenset({
        "unsupported_accepted_scope", "invalid_or_unsupported_llm_plan",
        "invalid_registered_search_layout", "unsupported_registered_plan",
        "plan_recovery_exhausted", "invalid_plan_wire_schema", "plan_injection_blocked",
    }),
}
_ASSESSMENT_STOP_MESSAGES = {
    "evaluation_criteria_unresolved": "실행 가능한 최종 평가 기준을 확정하지 못했어요.",
    "unsupported_accepted_scope": "합의된 분석 범위를 현재 평가 도구가 지원하지 않아요.",
    "invalid_or_unsupported_llm_plan": "연구 역할이 제출한 평가 계획을 실행 도구에서 검증하지 못했어요.",
    "invalid_registered_search_layout": "등록된 분할 조건에서 유효한 개발 검증 구성을 만들 수 없었어요.",
    "unsupported_registered_plan": "등록된 평가 계획의 조건을 현재 평가 도구가 지원하지 않아요.",
    "plan_recovery_exhausted": "허용된 계획 재작성 횟수 내에 실행 가능한 평가 계획을 확정하지 못했어요.",
    "invalid_plan_wire_schema": "연구 응답이 평가 계획의 입력 형식과 일치하지 않았어요.",
    "plan_injection_blocked": "연구 응답이 계획 입력의 안전 검사를 통과하지 못했어요.",
    "research_budget_exhausted": "허용된 연구 호출 수 한도로 다음 연구 단계를 진행할 수 없어요.",
    "runtime_exhausted": "허용된 연구 시간 한도에 도달했어요.",
    "transport_failed": "연구 응답을 확인하지 못해 작업을 중단했어요.",
    "blocked_needs_data": "합의된 연구에 필요한 자료 조건을 충족하지 못했어요.",
    "declined": "상담에서 분석 범위를 확정하지 않아 작업을 중단했어요.",
    "rule_first": "상담에서 모델보다 규칙 기반 접근을 먼저 검토하기로 했어요.",
    "search_only": "연구 역할이 탐색 결과만 보고하기로 했어요.",
    "needs_enrichment": "연구 역할이 추가 자료나 연구가 필요하다고 판단했어요.",
    "hold": "연구 역할이 다음 평가 단계로 진행하지 않기로 했어요.",
    "report": "연구 역할이 현재 연구 결과만 보고하기로 했어요.",
    "invalid_freeze_choice": "연구 역할이 지정한 후보와 비교 기준이 검증 조건에 맞지 않아 모델을 동결하지 않았어요.",
    "separate_study": "연구 역할이 별도 연구가 필요하다고 판단했어요.",
}


def public_assessment_stage(stage):
    return stage if type(stage) is str and stage in _ASSESSMENT_FAILURE_STAGES else None


def public_assessment_stage_label(stage):
    return _ASSESSMENT_STAGE_LABELS.get(public_assessment_stage(stage))


def public_assessment_stop(state):
    """Bounded diagnostic-only projection, independent of evaluator authority."""
    if type(state) is not dict:
        return None
    stage = public_assessment_stage(state.get("assessment_stage"))
    status = state.get("assessment_status")
    if type(status) is not str or stage not in _ASSESSMENT_STOP_STAGES.get(status, ()):
        return None
    reason = state.get("assessment_reason")
    if type(reason) is not str or reason not in _ASSESSMENT_STOP_REASONS.get(status, ()):
        reason = status
    return {"stage": stage, "status": status, "reason": reason,
            "message": (f"{_ASSESSMENT_STAGE_LABELS[stage]} 단계: {_ASSESSMENT_STOP_MESSAGES[reason]} "
                        "이미 사용한 실행 권한은 다시 쓰지 않아요.")}

# Class labels are fixed technical names. Unknown/custom exception names can
# themselves contain data, so they do not become free-text diagnostics.
_ASSESSMENT_FAILURE_KINDS = frozenset({
    "EvaluatorProcessFailure",
    "_Stopped", "_BudgetExhausted", "ValueError", "TypeError", "KeyError", "IndexError",
    "AttributeError", "RuntimeError", "AssertionError", "MemoryError", "OverflowError",
    "ZeroDivisionError", "ArithmeticError", "ImportError", "ModuleNotFoundError", "NotImplementedError",
    "OSError", "IOError", "PermissionError", "FileNotFoundError", "FileExistsError", "IsADirectoryError",
    "NotADirectoryError", "TimeoutError", "ConnectionError", "BrokenPipeError", "EOFError",
    "UnicodeError", "UnicodeDecodeError", "JSONDecodeError", "ValidationError", "BrokerError",
    "TransportFailure", "TableResourceError", "ArtifactIntegrityError", "ParserError",
    "EmptyDataError", "OperationalError", "IntegrityError", "ProgrammingError", "DatabaseError",
    "UnexpectedException",
})
_ASSESSMENT_STAGE_STATES = frozenset({
    "running", "completed", "search_completed_for_assessment", "confirmation_committed",
    "assessment_completed", "failed", "unknown",
}) | frozenset(_ASSESSMENT_STOP_STAGES)


def public_assessment_failure(diagnostic):
    """Safe UI projection: stage and exception type only, never traceback."""
    if type(diagnostic) is not dict:
        return None
    stage, kind = diagnostic.get("stage"), diagnostic.get("kind")
    if (type(stage) is not str or stage not in _ASSESSMENT_FAILURE_STAGES
            or type(kind) is not str or kind not in _ASSESSMENT_FAILURE_KINDS):
        return None
    projected = {"stage": stage, "kind": kind}
    if kind == "EvaluatorProcessFailure":
        from .evaluator_failure import EVALUATOR_ERROR_CODES
        code = diagnostic.get("error_code")
        if type(code) is str and code in EVALUATOR_ERROR_CODES:
            projected["error_code"] = code
    return projected


def _assessment_failure_receipt(error, *, generation, stage, stage_state, terminal):
    """Capture app code coordinates without formatting exceptions or reading data.

    Traverse the traceback directly: no source snippets, locals, absolute
    paths, exception messages, arguments, causes, or provider payloads. Only
    static harness module/function identifiers survive, at most 12 frames.
    """
    import re

    root = Path(__file__).absolute().parent
    identifier = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
    special = {"<module>", "<lambda>", "<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>"}
    frames = []
    current = error.__traceback__
    while current is not None:
        code = current.tb_frame.f_code
        try:
            source = Path(code.co_filename)
            relative = source.absolute().relative_to(root)
            components = (*relative.parts[:-1], relative.stem)
            if relative.suffix != ".py" or not all(identifier.fullmatch(x) for x in components):
                raise ValueError
            module = ".".join(("harness", *components))
            expected_module = module.removesuffix(".__init__")
            if current.tb_frame.f_globals.get("__name__") not in (module, expected_module):
                raise ValueError
            function = code.co_name
            if not identifier.fullmatch(function) and function not in special:
                function = "<unknown>"
            if type(current.tb_lineno) is int and 1 <= current.tb_lineno <= 10_000_000:
                frames.append({"module": module, "function": function, "line": current.tb_lineno})
                frames = frames[-12:]
        except (OSError, ValueError, TypeError):
            pass  # non-harness frame or malformed code path; do not export it
        current = current.tb_next
    kind = type(error).__name__
    receipt = {"schema_version": "assessment-technical-failure.v1", "generation": generation,
            "stage": stage if type(stage) is str and stage in _ASSESSMENT_FAILURE_STAGES else "unknown",
            "stage_state": stage_state if type(stage_state) is str and stage_state in _ASSESSMENT_STAGE_STATES else "unknown",
            "kind": kind if kind in _ASSESSMENT_FAILURE_KINDS else "UnexpectedException",
            "status": terminal, "frames": frames}
    from .evaluator_failure import EvaluatorProcessFailure, EVALUATOR_ERROR_CODES, LEDGER_STATES
    if (type(error) is EvaluatorProcessFailure and type(error.error_code) is str
            and error.error_code in EVALUATOR_ERROR_CODES):
        receipt["error_code"] = error.error_code
        receipt["evaluator_ledger_status"] = (error.ledger_status if type(error.ledger_status) is str
            and error.ledger_status in LEDGER_STATES else "unknown")
        receipt["evaluator_failure_receipt_recorded"] = error.failure_receipt_recorded is True
    return receipt


def _record_assessment_failure(project, receipt):
    """Persist one private diagnostic without replacing an earlier receipt."""
    from ._artifact_io import json_bytes

    path = project / "assessment_failure.json"
    data = json_bytes(receipt)
    # This worker is single-generation. Exclusive creation avoids clobbering
    # a prior diagnostic even if the host filesystem is unexpectedly reused.
    # State is separately persisted if storage or this write fails.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())

def run_assessment_studio_worker(project, claim, generation, *, run_assessment, deadline_monotonic=None):
    """Host-only worker entrypoint for the actual assessment app pipeline.

    The launcher must already have bound this child to the durable generation
    and delivered the exact private ticket over a host channel. The injected
    callable is trusted app code, not a browser control or research role.
    No legacy fallback, resume, or holdout body access is performed here.
    """
    from . import studio_lifecycle as lifecycle, studio
    from .assessment_host import ClaimedAssessmentHost
    from .assessment_runtime import DEVELOPMENT_REPORT_WRITTEN
    from .combined_assessment_authority import CombinedAssessmentHostAuthority
    from ._artifact_io import read_artifact_bytes, sha256, require_plain
    from .broker.dot_assessment_transport import DotAssessmentResearchTransport

    project = Path(project)
    lifecycle.check_worker(project, generation)
    require_plain(project)
    state, meta = read_json(project / "state.json"), read_json(project / "meta.json")
    session = None
    state.update(assessment_stage="bootstrap", assessment_status="running")
    try:
        if (type(claim) is not ClaimedAssessmentHost or not callable(run_assessment)
                or state.get("generation") != generation or state.get("status") != "running"
                or state.get("turn") != 0 or (project / "dot-assessment-mailbox").exists()
                or (project / "run").exists() or (project / "cancel").exists()
                or meta.get("id") != project.name
                or claim.authority.project_id != project.name or claim.authority.draft_id != project.name
                or meta.get("assessment_mode") is not True or meta.get("provider") != "dot-assessment-research-mailbox"
                or studio.assessment_scope_sha256(meta["message"], meta["research_mode"]) != claim.authority.approved_scope_sha256
                or sha256(read_artifact_bytes(project / "input.csv", limit=MAX_DATA_BYTES)) != claim.authority.development_sha256
                or claim.authority.upload_sha256 != claim.authority.development_sha256
                or any(meta.get(field) != getattr(claim.authority, field)
                       for field in ("model", "effort", "max_calls", "max_seconds", "max_response_bytes", "final_capable"))):
            raise ValueError("Assessment launch differs from host claim.")
        # Validate committed metadata only. The actual holdout body remains
        # restricted to the evaluator, not read by this worker bootstrap.
        if type(claim.authority) is CombinedAssessmentHostAuthority:
            remaining = (deadline_monotonic - monotonic()) if type(deadline_monotonic) in (int,float) else -1
            if (not math.isfinite(remaining) or not 0 < remaining <= claim.authority.max_seconds
                    or meta.get("combined_admission_calls") != claim.authority.admission_calls
                    or meta.get("combined_total_calls") != claim.authority.planning.max_calls
                    or meta.get("combined_total_seconds") != claim.authority.planning.max_seconds):
                raise ValueError("Combined worker does not bind original research budget and live deadline.")
        elif deadline_monotonic is not None or any(key in meta for key in (
                "combined_admission_calls", "combined_total_calls", "combined_total_seconds")):
            raise ValueError("Separated assessment cannot use combined admission budget.")
        claim.verify_source()
        transport = DotAssessmentResearchTransport(project / "dot-assessment-mailbox",
            **claim.research_settings(), cancelled=lambda: (project / "cancel").exists(),
            deadline_monotonic=deadline_monotonic)
        state.update(tokens=0, messages=[], waited_seconds=0, started=time(), ended=None, error="")
        session = _AssessmentSession(project, meta, transport, state)
        session.check_cancel()
        session.publish(assessment_stage="intake_preflight", assessment_status="running")
        exitcode = run_assessment(project=project, claim=claim, session=session)
        if type(exitcode) is not int or exitcode not in (0, DEVELOPMENT_REPORT_WRITTEN):
            raise _Stopped("앱 평가 단계가 완료되지 않았습니다.")
        session.check_cancel()
        session.sync_usage()
        # This terminal worker fact alone is not verified scoring authority;
        # _assessment_details and the publication verifier distinguish it.
        state["status"] = "development_report_completed" if exitcode == DEVELOPMENT_REPORT_WRITTEN else "completed"
    except Exception as error:
        # Retain actionable code coordinates, never raw exception strings,
        # locals, source snippets or external/absolute paths. A technical
        # receipt is diagnostic only: it grants no retry or evaluation right.
        terminal = "cancelled" if (project / "cancel").exists() else "failed"
        if (terminal == "failed" and type(error) is _BudgetExhausted
                and error.budget_status in {"research_budget_exhausted", "runtime_exhausted"}):
            # Intake/session exhaustion can raise before a normal stage result
            # exists. Keep the actual bounded resource stop visible, without
            # preserving exception text or consulting an evaluator.
            state.update(assessment_status=error.budget_status, assessment_reason=error.budget_status)
        receipt = _assessment_failure_receipt(error, generation=generation,
            stage=state.get("assessment_stage"), stage_state=state.get("assessment_status"), terminal=terminal)
        recorded = False
        try:
            _record_assessment_failure(project, receipt)
            recorded = True
        except (OSError, ValueError, TypeError):
            pass  # a diagnostic write cannot replace the original failure
        diagnostic = {"stage": receipt["stage"], "kind": receipt["kind"], "receipt_recorded": recorded}
        if "error_code" in receipt:
            diagnostic["error_code"] = receipt["error_code"]
        state.update(status=terminal, diagnostic=diagnostic)
    if session is not None:
        session.sync_usage()
    state.update(ended=time(), offer=False, assessment_card_sha256=None)
    atomic_json(project / "state.json", state)
    return 0 if state["status"] in ("completed", "development_report_completed") else 1


def _assessment_child(project, claim, generation, run_assessment, released, deadline_monotonic=None):
    # Multiprocessing's private parent pipe passes only trusted host objects.
    # No arguments/environment/browser JSON carry a private claim or receipt.
    if not released.wait(timeout=30):
        raise SystemExit(1)
    raise SystemExit(run_assessment_studio_worker(project, claim, generation,
                                                  run_assessment=run_assessment, deadline_monotonic=deadline_monotonic))


class _AssessmentProcess:
    def __init__(self, process, released):
        self._process = process
        # Keep the spawn handoff primitive alive until child bootstrap ends.
        self._released = released
        self.pid = process.pid

    def wait(self):
        self._process.join()
        return self._process.exitcode


def assessment_launcher(run_assessment, *, deadline_monotonic=None):
    """Factory for Studio's trusted host launcher, using a fresh child.

    run_assessment must be trusted, importable host app code (or a trusted
    picklable partial). This is not a general evaluator isolation claim: no
    keys or protected-body access should be passed to the research process.
    """
    if not callable(run_assessment):
        raise ValueError("Require an app-owned assessment pipeline.")

    def launch(project, claim, generation):
        from multiprocessing import get_context
        from . import studio_lifecycle as lifecycle
        # Spawn, not a fork of a threaded HTTP server with inherited locks.
        ctx = get_context("spawn")
        released = ctx.Event()
        process = ctx.Process(target=_assessment_child,
            args=(project, claim, generation, run_assessment, released, deadline_monotonic))
        process.start()
        try:
            lifecycle.register(project, process.pid, generation, assessment=True)
            released.set()
        except BaseException:
            process.terminate()
            process.join()
            raise
        return _AssessmentProcess(process, released)

    return launch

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


def run(project, settings, *, prior_intake=None):
    if settings.get("provider") == "dot-dev-mailbox" and (
            prior_intake is not None or (project / "dot-dev-mailbox").exists()):
        raise _Stopped("DEV Dot 프로젝트는 새 실행만 허용하며 이전 호출을 재사용하지 않습니다.")
    state = dict(status="running", messages=[], turn=0, offer=False, tokens=0, waited_seconds=0,
                 error="", started=time(), ended=None)
    if prior_intake:
        state.update(prior_intake["progress"])
    if settings.get("generation"):
        state["generation"] = settings["generation"]
    atomic_json(project / "state.json", state)
    try:
        meta = read_json(project / "meta.json")
        transport = (_transport(settings, project=project, meta=meta)
                     if settings.get("provider") == "dot-dev-mailbox" else _transport(settings))
        if type(transport) is DotDevMailboxTransport:
            session = _DotDevSession(project, meta, transport, state)
        else:
            session = _Session(project, meta, transport, state,
                               allow_brief_effort=settings.get("allow_brief_effort", True))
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
              worker_deadline(lambda: session.deadline)):
            summary = run_pipeline(
                data=data, output_dir=project / "run", config=meta.get("config"),
                customer_client=session.answer, service_client=session,
                design_budget=session.design_budget, no_public_data=not public_research,
                evaluate_holdout=not meta.get("search_only", False), llm_owned_research=True,
                ontology_options={"public_research": public_research},
                intake_attempts=intake_attempts, max_consultation_turns=None,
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
