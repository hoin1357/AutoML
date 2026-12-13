"""Run one local Studio project. Only the launch pipe carries provider credentials."""

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep, time

from ._artifact_io import read_json
from .broker import BrokerError
from .broker.codex_transport import CodexCLITransport
from .broker.transport import OpenAIResponsesTransport, TransportFailure
from .model_lab.orchestration import DesignBudget
from .model_lab.orchestration.journal import atomic_json
from .pipeline import run_pipeline


class _Stopped(RuntimeError):
    """A host decision with a safe, user-facing explanation."""


def _transport(settings):
    model = settings["model"]
    effort = settings.get("effort") or None
    if settings["provider"] == "codex-cli":
        return CodexCLITransport(model, executable=os.environ.get("CODEX_APP_RUNTIME_CLI_PATH") or "codex",
                                 reasoning_effort=effort or "medium")
    if settings["provider"] != "openai" or not settings.get("key"):
        raise _Stopped("설정에서 AI 연결을 확인해 주세요.")
    return OpenAIResponsesTransport(model, api_key=settings["key"], timeout_seconds=300,
                                    max_output_tokens=16000, reasoning_effort=effort)


class _Session:
    """Adapt pipeline text prompts to the UI and meter every model attempt."""

    def __init__(self, project, meta, transport, state):
        self.project, self.meta, self.state = project, meta, state
        self.transport = transport
        self.live = transport is not None and transport.live
        self.deadline = monotonic() + meta["max_seconds"]

    def run_spec(self):
        return self.transport.run_spec()

    def publish(self, **changes):
        self.state.update(changes)
        atomic_json(self.project / "state.json", self.state)

    def check_cancel(self):
        if (self.project / "cancel").exists():
            raise _Stopped("사용자가 작업을 중단했습니다.")

    def remaining(self):
        self.check_cancel()
        seconds = self.deadline - monotonic()
        tokens = self.meta["max_tokens"] - self.state["tokens"]
        if seconds <= 0:
            raise _Stopped("설정한 작업 시간이 끝나 추가 AI 호출을 중단했습니다.")
        if tokens <= 0:
            raise _Stopped("상담을 포함한 전체 토큰 한도에 도달해 추가 AI 호출을 중단했습니다.")
        if self.state.get("usage_missing"):
            raise _Stopped("AI 제공자가 사용량을 보내지 않아 예산 확인을 위해 추가 호출을 중단했습니다.")
        return seconds, tokens

    def design_budget(self):
        seconds, tokens = self.remaining()
        return DesignBudget(research_mode=self.meta.get("research_mode", "guided"),
                            max_tokens=tokens, max_runtime_seconds=seconds, allow_library_install=False)

    def send(self, context):
        seconds, tokens = self.remaining()
        result = self.transport.send(replace(
            context, timeout_seconds=min(seconds, context.timeout_seconds or seconds),
            max_output_tokens=min(tokens, context.max_output_tokens or tokens),
        ))
        if self.live and result.status == "completed" and None in (result.input_tokens, result.output_tokens):
            self.state["usage_missing"] = True
        used = (result.input_tokens or 0) + (result.output_tokens or 0)
        self.publish(tokens=self.state["tokens"] + used)
        self.check_cancel()
        return result

    def answer(self, _prompt):
        self.check_cancel()
        messages = self.state["messages"]
        if not messages:
            text = self.meta["message"]
        else:
            self.remaining()
            # Read the recorded action rather than inferring consent from rendered prose.
            saved = self.project / "run" / "02_consultation"
            question = read_json(saved / "transcript.json")[-1]["text"]
            last = read_json(saved / "consultation_receipt.json")["calls"][-1]["envelope"]
            offer = last["action"] == "propose_scope_adjustment"
            messages.append({"role": "assistant", "text": question})
            turn = self.state["turn"] + 1
            self.publish(status="waiting", turn=turn, offer=offer)
            waiting = monotonic()
            reply = self.project / f"reply-{turn}.json"
            while not reply.exists():
                self.check_cancel()
                sleep(0.2)
            self.check_cancel()
            self.deadline += monotonic() - waiting
            text = read_json(reply)["text"]
        messages.append({"role": "user", "text": text})
        self.publish(status="running", offer=False)
        return text


def _error_message(error, project):
    if isinstance(error, _Stopped):
        return str(error)
    status = getattr(error, "transport_status", None)
    if status:
        return {
            "not_configured": "AI 인증에 실패했습니다. 연결 설정과 모델 권한을 확인해 주세요.",
            "quota_exceeded": "API 사용 한도나 잔액을 확인해 주세요.",
            "rate_limited": "AI 요청이 일시적으로 제한됐습니다. 잠시 후 다시 시도해 주세요.",
            "timeout": "AI 응답 대기 시간이 초과됐습니다. 연결 상태를 확인해 주세요.",
            "unsupported": "현재 환경에서 선택한 모델이나 연결 방식을 사용할 수 없습니다.",
            "rejected": "AI 요청이 거절됐습니다. 선택한 모델과 추론 설정을 확인해 주세요.",
        }.get(status, "AI 응답을 받지 못했습니다. 연결 설정을 확인해 주세요.")
    if isinstance(error, BrokerError):
        return "AI 답변이 상담 또는 데이터 검증 조건을 충족하지 못했습니다. 목표와 데이터 설명을 확인해 주세요."
    if isinstance(error, OSError):
        return "파일을 처리하지 못했습니다. 저장 공간과 폴더 권한을 확인해 주세요."
    if str(error).startswith("Split design failed after"):
        return "검증 가능한 평가 구간을 정하지 못했습니다. 날짜 범위와 그룹별 자료 건수를 확인해 주세요."
    if not (project / "run" / "05_splits" / "data_partition.json").exists():
        return "평가 자료를 분리하지 못했습니다. 날짜·식별자·결과 확정 시점과 자료 건수를 확인해 주세요."
    return "연구를 마치지 못했습니다. 진행 단계와 입력 자료의 구조를 확인해 주세요."


def run(project, settings):
    state = dict(status="running", messages=[], turn=0, offer=False, tokens=0,
                 error="", started=time(), ended=None)
    atomic_json(project / "state.json", state)
    try:
        meta = read_json(project / "meta.json")
        if meta.get("large"):
            from .studio_large import run_large
            session = _Session(project, meta, _transport(settings) if meta["config"]["advice"] else None, state)
            try:
                run_large(session)
            except ValueError as exc:
                # Only show the application's Korean validation messages, never raw library errors.
                msg = str(exc)
                if type(exc) is ValueError and msg and "가" <= msg[0] <= "힣":
                    raise _Stopped(msg) from None
                raise
            except _Stopped:
                raise
            except Exception:
                raise _Stopped("대용량 학습을 마치지 못했습니다. 열의 값과 형식, 디스크 공간을 확인하세요.") from None
            summary = {"status": "completed"}
        else:
            session = _Session(project, meta, _transport(settings), state)
            summary = run_pipeline(
                data=project / "input.csv", output_dir=project / "run", config=meta.get("config"),
                customer_client=session.answer, service_client=session,
                design_budget=session.design_budget, no_public_data=True,
            )
        session.check_cancel()
        if summary["status"] == "transport_failed":
            raise TransportFailure("design_run", summary["stages"]["design_run"].get("transport_status", "unavailable"))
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
        cancelled = (project / "cancel").exists()
        state.update(status="cancelled" if cancelled else "failed",
                     error="" if cancelled else _error_message(error, project))
    state.update(ended=time(), offer=False)
    atomic_json(project / "state.json", state)
    return 1 if state["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1]), json.loads(sys.stdin.buffer.readline())))
