"""Inactive rendering of app-approved grouped observations, never a model report."""
from __future__ import annotations

import json
from math import isfinite
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ._artifact_io import json_bytes
from .contracts.common import Contract, SHA256, canonical_sha256
from .observed_association import PhysicalColumn, ReportObserved
from .observed_grouped_summary import Statistic
from .studio_observed_approval import ObservedApproval

_MAX_FILE = 65_536
Code = Annotated[int, Field(ge=0, le=63)]


class FactRef(Contract, frozen=True):
    evidence_id: SHA256
    group_codes: list[Code] = Field(min_length=1, max_length=3)
    measure: PhysicalColumn
    statistic: Statistic


class Highlight(Contract, frozen=True):
    kind: Literal["highlight"]
    fact: FactRef


class Compare(Contract, frozen=True):
    kind: Literal["compare"]
    left: FactRef
    right: FactRef

    @model_validator(mode="after")
    def comparable(self):
        if ((self.left.evidence_id, self.left.measure, self.left.statistic) !=
                (self.right.evidence_id, self.right.measure, self.right.statistic)
                or self.left.group_codes == self.right.group_codes):
            raise ValueError("observed_report_incomparable_facts")
        return self


class Coverage(Contract, frozen=True):
    kind: Literal["coverage"]
    evidence_id: SHA256


NarrativeBlock = Annotated[Highlight | Compare | Coverage, Field(discriminator="kind")]


class ObservedNarrative(Contract, frozen=True):
    """Selection made by an app-invoked role after seeing exact eligible evidence."""

    action: Literal["report"]
    blocks: list[NarrativeBlock] = Field(min_length=1, max_length=8)


class NarrativeReceipt(Contract, frozen=True):
    """Private caller DTO made from the host's accepted role receipt, not HTTP input."""

    generation: Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
    evidence_sha256: SHA256
    plan_sha256: SHA256
    request_sha256: SHA256
    response_sha256: SHA256
    accepted_action_sha256: SHA256


def _fail():
    raise ValueError("observed_report_evidence_not_bound")


def _ref(records, reference):
    if reference not in records:
        _fail()
    return records[reference]


def _text(value):
    # Quote identifiers for plain text, not as Markdown/HTML or spreadsheet cells.
    return json.dumps(value, ensure_ascii=True, allow_nan=False)


def _fact(records, pointer):
    record = _ref(records, pointer.evidence_id)
    matches = [item for item in record["buckets"] if item["group_codes"] == pointer.group_codes]
    if len(matches) != 1:
        _fail()
    bucket = matches[0]
    measure = bucket["measures"].get(pointer.measure)
    if not measure or measure.get("status") != "measured":
        _fail()
    value = measure.get("statistics", {}).get(pointer.statistic)
    if type(value) not in {int, float} or not isfinite(value):
        _fail()
    return {
        "evidence_id": pointer.evidence_id, "group_codes": list(pointer.group_codes), "field": pointer.measure,
        "statistic": pointer.statistic, "value": value, "valid_n": measure["n"], "group_rows": bucket["rows"],
        "missing": measure["missing"], "invalid": measure["invalid"],
    }


def _coverage(record):
    return {
        "evidence_id": record["evidence_id"], "group_fields": list(record["group_fields"]), "rows": record["rows"],
        "included_group_rows": record["included_group_rows"], "missing_group_rows": record["missing_group_rows"],
        "undeclared_group_rows": record["undeclared_group_rows"],
        "released_buckets": len(record["buckets"]), "suppressed_buckets": record["suppressed_buckets"],
        "quantile_method": record["quantile_method"],
    }


def _line(fact):
    statistic = {"median": "중앙값", "iqr": "사분위 범위", "range": "범위(최대-최소)"}[fact["statistic"]]
    return (f"그룹 {_text(fact['group_codes'])} · {_text(fact['field'])} · "
            f"{statistic} = {_text(fact['value'])}; 유효 {fact['valid_n']}/{fact['group_rows']}개 "
            f"(비어 있음 {fact['missing']}개, 숫자 아님 {fact['invalid']}개)")


def build_grouped_observed_report(approval: ObservedApproval, *, turn, offer_sha256, disposition: ReportObserved,
                                  records, narrative: ObservedNarrative, receipt: NarrativeReceipt,
                                  check_limits, expected_source_claim_sha256=None):
    """Called only by stock worker after authenticated, accepted app-role response.

    This reads no raw view and never consults the predictive pipeline. No path is
    written here; only an authorized host can publish these project-bound bytes.
    """
    if (type(approval) is not ObservedApproval or type(disposition) is not ReportObserved
            or type(narrative) is not ObservedNarrative or type(receipt) is not NarrativeReceipt):
        _fail()
    check_limits()
    # Freeze the accepted DTOs before selection/rendering; the result is one generation's receipt.
    disposition = ReportObserved.model_validate_json(disposition.model_dump_json())
    narrative = ObservedNarrative.model_validate_json(narrative.model_dump_json())
    selected = approval.select_grouped_report(turn=turn, offer_sha256=offer_sha256,
                                             request=disposition, records=records,
                                             expected_source_claim_sha256=expected_source_claim_sha256)
    accepted = narrative.model_dump(mode="json")
    if (receipt.evidence_sha256 != canonical_sha256(selected)
            or receipt.accepted_action_sha256 != canonical_sha256(accepted)
            or not selected or any(item["plan_sha256"] != receipt.plan_sha256 for item in selected)):
        _fail()
    bound = {item["evidence_id"]: item for item in selected}
    blocks = []
    body = ["관측 자료 요약", "이 자료에 기록된 관측만 요약합니다. 학습 모델, 독립평가, 예측은 없습니다.",
            "수치 단위는 검증하지 않았으며 원본 수치 스케일 그대로입니다.",
            "그룹 번호는 승인한 그룹값 순서의 0부터 시작하는 코드입니다. 원본 그룹값은 싣지 않습니다.",
            "표본이 부족한 그룹이나 통계는 표시하지 않습니다. 표시한 차이로 인과나 일반화를 판단하지 않습니다."]
    used = set()
    for block in narrative.blocks:
        if type(block) is Coverage:
            c = _coverage(_ref(bound, block.evidence_id))
            used.add(block.evidence_id)
            body.append(f"자료 범위: 전체 {c['rows']}행 중 승인 그룹 {c['included_group_rows']}행. "
                        f"그룹값 없음 {c['missing_group_rows']}행, 미승인 그룹값 {c['undeclared_group_rows']}행. "
                        f"공개 그룹 {c['released_buckets']}개, 표시하지 않은 그룹 {c['suppressed_buckets']}개.")
            blocks.append({"kind": "coverage", "measured": c})
        elif type(block) is Highlight:
            fact = _fact(bound, block.fact)
            used.add(block.fact.evidence_id)
            body.append(f"LLM이 고른 관측 요약: {_line(fact)}")
            blocks.append({"kind": "highlight", "measured": fact})
        elif type(block) is Compare:
            left, right = _fact(bound, block.left), _fact(bound, block.right)
            used.add(block.left.evidence_id)
            # Keep the LLM's order; no computed rank, difference, recommendation or inference.
            body.extend(("LLM이 고른 관측 비교:", _line(left), _line(right)))
            blocks.append({"kind": "compare", "measured": [left, right]})
        else:
            _fail()
    if used != set(bound):
        _fail()
    # Mandatory denominators/suppression in a footer are display provenance, not analysis.
    coverage = [_coverage(item) for item in selected]
    for c in coverage:
        body.append(f"근거: {c['evidence_id']}; 그룹 필드 {_text(c['group_fields'])}; "
                    f"전체 {c['rows']}행, 승인 그룹 {c['included_group_rows']}행, "
                    f"표시하지 않은 그룹 {c['suppressed_buckets']}개.")
    artifact = {
        "kind": "studio_observed_report.v1", "scope": "description_only",
        "project_id": approval.project.name, "approval_turn": turn, "offer_sha256": offer_sha256,
        "receipt": receipt.model_dump(mode="json"), "evidence_ids": disposition.evidence_ids.copy(),
        "model_created": False, "official_evaluation": False, "prediction": False,
        "coverage": coverage, "blocks": blocks, "text": "\n\n".join(body) + "\n",
    }
    raw = json_bytes(artifact)
    if len(raw) > _MAX_FILE:
        _fail()
    check_limits()
    return raw
