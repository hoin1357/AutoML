"""Schema-only, opt-in approval for exact static combinations. Never inspect data rows."""

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .broker.capabilities import _column_name, reserved_identifier
from .contracts.common import canonical_sha256


class CompositeContractError(ValueError):
    """Refuse this evaluation design; never silently change its unit."""


class CompositeProposal(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    group_fields: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(min_length=2, max_length=64)
    target: str = Field(min_length=1, max_length=256)
    unseen_unit: str = Field(min_length=1, max_length=240)
    excluded_fields: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(max_length=512)


_RESERVED_OPTIONS = frozenset({
    "composite", "group_fields", "group_columns", "group_cols", "duplicate_group_columns",
    "composite_group_columns", "composite_group_fields", "composite_approval", "composite_receipt", "excluded_fields",
    "approval_sha256", "unseen_unit",
})


def has_composite_intent(options, *, nullable_role_composite=False) -> bool:
    """Recognize explicit composite geometry before typed parsing can drop it."""
    if not isinstance(options, Mapping):
        return False
    keys = _RESERVED_OPTIONS.intersection(options)
    if nullable_role_composite and options.get("composite") is None:
        keys = keys - {"composite"}
    return bool(
        keys
        or any(isinstance(options.get(k), (list, tuple, dict)) for k in ("group", "group_col"))
        or any(isinstance(options.get(k), str) and options[k].startswith("composite") for k in ("mode", "split_mode"))
        or any(isinstance(k, str) and k.startswith("composite_") for k in options)
    )


def reject_unapproved_composite_options(options, *, nullable_role_composite=False):
    if has_composite_intent(options, nullable_role_composite=nullable_role_composite):
        raise CompositeContractError("조합 평가는 자료 검토에서 제시한 조건을 직접 승인해야 합니다.")


def _check(condition):
    if not condition:
        raise CompositeContractError("단일 자료의 정적 조합 기준과 별도 결과 열을 확인하세요.")


def _offer(terms):
    digest = canonical_sha256(terms)
    accept = f"조합 승인 {digest}"
    groups = " → ".join(f"〈{name}〉" for name in terms["group_fields"])
    excluded = ", ".join(terms["excluded_fields"]) or "없음"
    return {
        "terms": terms,
        "approval_sha256": digest,
        "accept_text": accept,
        "text": (
            f"이 순서의 값이 모두 같은 행을 한 조합으로 묶습니다: {groups}\n"
            "앱에 저장된 글자가 정확히 같아야 합니다(예: 01, 1, 1.0은 각각 다름). 빈칸과 앞뒤 공백은 허용하지 않습니다.\n"
            f"결과 열: {terms['target']}\n조합에서 제외할 추가 열: {excluded}\n"
            f"제안된 평가 단위: {terms['unseen_unit']}\n"
            "지금은 전체 행과 고유 조합 수를 확인하는 미리보기만 합니다. 자료 분할, 모델 학습, 독립평가, 예측은 하지 않습니다.\n"
            "확인할 내용: 조합 열은 모두 판단 전에 알 수 있고, 행 번호·날짜·다른 결과·사후 정보는 없습니다. "
            "이 평가는 기록된 새 값 조합에만 해당합니다. 새 개체나 실제 배치, 미래 시점 성능을 보장하지 않습니다. "
            "맞으면 아래 승인 문구를 그대로 보내세요. 다르면 승인하지 마세요.\n"
            + accept
        ),
    }


def composite_offer(review: dict, source: dict) -> dict:
    """Build a local customer offer, bound to the draft and schema, not an evaluation right."""
    _check(isinstance(source, dict) and isinstance(review, dict) and not source.get("tables"))
    from .studio_overview import single_file_role
    _check(isinstance(source.get("id"), str) and source["id"] and type(source.get("rows")) is int
           and source["rows"] >= 2 and single_file_role(source) not in {"predict", "submission", "ambiguous"})
    _check(not any(source.get(k) for k in ("presplit", "pre_split", "holdout_file", "holdout_path", "external_holdout")))
    _check(not source.get("files") or len(source["files"]) == 1)
    options = review.get("options", {})
    _check(review.get("strategy") == "single" and review.get("indices") == [0]
           and type(review["indices"][0]) is int and not review.get("join_keys"))
    _check(isinstance(options, dict) and options.get("mode") == "composite"
           and not (options.keys() - {"mode", "group", "id", "origin", "settled", "lag"})
           and all(options.get(k, "") == "" for k in ("group", "id", "origin", "settled"))
           and options.get("lag") is None)
    try:
        p = CompositeProposal.model_validate(review.get("composite"))
    except ValueError as exc:
        raise CompositeContractError("조합 제안 형식이 올바르지 않습니다.") from exc
    desc = p.unseen_unit
    _check(desc == desc.strip() and desc.isprintable())
    cols = source.get("columns")
    _check(isinstance(cols, list) and all(isinstance(c, str) for c in cols))
    normalized = {c.casefold() for c in cols}
    _check(len(cols) == len(normalized) and "__automl_composite_unit_v1" not in normalized)
    _check(all(isinstance(source.get(key), list) for key in ("ids", "dates")))
    fields = [*p.group_fields, p.target, *p.excluded_fields]
    _check(len(fields) == len(set(fields)))
    try:
        _check(all(col in cols and _column_name(col) == col and not reserved_identifier(col) for col in fields))
    except ValueError as exc:
        raise CompositeContractError("조합에는 이 표에서 공개한 정확한 열 이름만 사용할 수 있습니다.") from exc
    # Reject metadata already marked as identifiers or clocks; unknown meanings need human attestation.
    _check(not (set(p.group_fields) | {p.target}) & (set(source["ids"]) | set(source["dates"])))
    terms = {
        "schema_version": "studio-composite-terms.v1", "source_id": source["id"],
        "source_schema_sha256": canonical_sha256({k: source[k] for k in ("columns", "ids", "dates", "rows")}),
        "strategy": "single-static-exact", "coverage": "unseen-recorded-combinations",
        "key_version": "ordered-staged-text-v1",
        "timing_assertion": "all-components-known-before-decision",
        "execution_scope": "source-geometry-preview-only",
        **p.model_dump(),
    }
    return _offer(terms)


def approve_composite(offer: dict, response: str) -> dict:
    """Use with an application-generated/rederived offer, never accept a caller-supplied offer."""
    _check(isinstance(offer, dict) and isinstance(offer.get("terms"), dict))
    expected = _offer(offer["terms"])
    if offer != expected or type(response) is not str or response != expected["accept_text"]:
        raise CompositeContractError("이번 조합 기준에 대한 일치하는 명시적 승인이 없습니다.")
    return {"schema_version": "studio-composite-approval.v1", "approval_sha256": expected["approval_sha256"],
            "terms": expected["terms"]}
