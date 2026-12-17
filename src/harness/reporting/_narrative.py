"""One optional prose pass over customer-facing aggregates, after evaluation."""

from pathlib import Path
import re
from typing import TYPE_CHECKING

from pydantic import field_validator

from harness import _llm_json
from harness.broker import APITransport, RoleContext
from harness.broker.injection_guard import validate_output
from harness.broker.release import canonical_json, customer_report_instruction
from harness.broker.transport import send_attempt
from harness.contracts.common import Contract

if TYPE_CHECKING:
    from .customer_report import _Brief


class ReportNarrative(Contract):
    takeaway: str
    prepare: str
    record: str
    compare: str

    @field_validator("*")
    @classmethod
    def customer_sentence(cls, value: str) -> str:
        # The host owns measurements, comparisons, limitations and all use decisions.
        if (not re.fullmatch(r"[가-힣][가-힣 ,·]{6,57}[가-힣]\.", value)
                or re.search(r"가설|모델|알고리즘|후보|채택|선정|승인|배포|보장|반드시|무조건|확실히|"
                             r"퍼센트|백분율|(?:[일이삼사오육칠팔구십백천만억]+|한|두|세|네|다섯|열) ?(?:건|명|배|원|할)\b|"
                             r"(즉시|바로|자동으로|그대로) ?(?:도입|사용|적용|실행|취소)|"
                             r"(?:취소|삭제|적용|도입|판매|거절|발송|연락|지급)하세요|"
                             r"(?:늘었|줄었|개선됐|향상됐|높아졌|낮아졌|더 좋|우수|정확도)", value)):
            raise ValueError("Invalid customer guidance")
        return value


def request_narrative(transport: APITransport, prompts_dir: Path, brief: "_Brief") -> tuple[ReportNarrative | None, str]:
    """Never pass the raw report, source rows, case examples or design journal to the writer."""
    if not brief.approved or not brief.values:
        return None, "not_approved"
    payload = {
        "업무": brief.question or brief.title, "목적": brief.purpose,
        "상담에서 정한 조건": dict(brief.facts), "평가 범위": brief.scope,
        "결과": brief.headline, "비교": brief.context,
        "집계": [f"{item.group} {item.amount}{item.outcome}" for item in brief.findings],
        "주의": brief.warning, "사용 조건": brief.action,
    }
    if not brief.findings:
        payload["집계"] = [{"방식": name, "값": value, "단위": brief.unit} for name, value in brief.values]
    try:
        validate_output(payload, "")
        instruction = customer_report_instruction(prompts_dir)
        context = RoleContext(
            (("system", instruction), ("user", canonical_json(payload))),
            "customer_report", "ReportNarrative", canonical_json(ReportNarrative.model_json_schema()),
            timeout_seconds=75, max_output_tokens=1536,
        )
        response = send_attempt(transport, context)
        if response.status != "completed":
            return None, response.status
        narrative = ReportNarrative.model_validate(_llm_json.loads(response.output))
        validate_output(narrative.model_dump(), instruction)
        return narrative, "accepted"
    except ValueError:
        return None, "invalid"
    except Exception as error:
        # An optional writing failure must not discard an already scored result.
        if getattr(error, "budget_status", None):
            return None, error.budget_status
        if getattr(error, "host_stop", False):
            raise
        return None, "unavailable"
