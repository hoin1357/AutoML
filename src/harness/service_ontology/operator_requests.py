"""Turn unresolved data needs into a service operator worklist."""

import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, model_serializer, model_validator

from harness.contracts.common import Contract, ID, canonical_sha256

from .catalog import OperatorDataCategory, ServiceGap, ServiceOntology


_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_Priority = Literal["blocking", "high_value_enrichment"]


class OperatorDataRequest(Contract):
    request_id: ID
    source_gap_id: ID | None = None
    reference_id: ID | None = None
    data_category: OperatorDataCategory
    priority: _Priority
    title: _Text
    why_needed: _Text
    join_keys: list[_Text]
    required_columns: list[_Text] = Field(min_length=1)
    required_timestamp_column: _Text
    expected_cadence: _Text
    operator_action: _Text
    interim_behavior: _Text
    failure_cause: _Text | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.failure_cause is None:
            data.pop("failure_cause", None)
        return data

    @model_validator(mode="after")
    def check_data_requirements(self) -> Self:
        if self.source_gap_id is None and self.reference_id is None:
            raise ValueError("Operator request needs a source gap or external reference")
        if len(self.join_keys) != len(set(self.join_keys)) or len(self.required_columns) != len(set(self.required_columns)):
            raise ValueError("Operator request columns must be distinct within each list")
        if not {*self.join_keys, self.required_timestamp_column}.issubset(self.required_columns):
            raise ValueError("Required columns must include join keys and the timestamp column")
        return self


class OperatorDataRequestBundle(Contract):
    schema_version: Literal["operator-data-requests.v1"] = "operator-data-requests.v1"
    audience: Literal["service_operator"] = "service_operator"
    service_id: ID
    service_name: _Text
    auto_enriched_public: list[ID]
    requests: list[OperatorDataRequest]
    interim_behavior: _Text

    @model_validator(mode="after")
    def check_classification(self) -> Self:
        joined = set(self.auto_enriched_public)
        requests = {request.request_id for request in self.requests}
        if len(joined) != len(self.auto_enriched_public) or len(requests) != len(self.requests):
            raise ValueError("Operator bundle repeats a reference or request identifier")
        if any(request.reference_id in joined for request in self.requests):
            raise ValueError("An auto-enriched reference cannot also need operator provisioning")
        return self


_CATEGORY_LABELS = {
    "realtime_stream": "실시간 데이터 연결",
    "internal_snapshot": "내부 데이터 스냅샷 연결",
    "historical_archive": "과거 데이터 보관본 연결",
    "external_api_credentials": "외부 API 접근 설정",
}
_TIME_COLUMNS = {
    "realtime_stream": "available_at",
    "internal_snapshot": "snapshot_at",
    "historical_archive": "issued_at",
    "external_api_credentials": "available_at",
}
_CADENCES = {
    "realtime_stream": "이벤트 발생 시 또는 데이터 원본의 갱신 주기",
    "internal_snapshot": "각 결정 시점 전 또는 합의한 스냅샷 주기",
    "historical_archive": "요청 기간 전체와 원본 발행 주기",
    "external_api_credentials": "최초 연결 시 설정하고 만료 전에 갱신",
}
_LEGACY_CATEGORIES = (
    ("external_api_credentials", re.compile(
        r"\b(?:api keys?|api credentials?|access tokens?)\b|API\s*(?:키|인증|접근 권한)", re.I,
    )),
    ("historical_archive", re.compile(
        r"\b(?:historical|forecast) archives?\b|\barchived forecasts?\b|과거\s*예보|예보\s*(?:이력|보관본)", re.I,
    )),
    ("realtime_stream", re.compile(
        r"\b(?:live|realtime|real[- ]time) (?:[\w]+ )?(?:streams?|feeds?|inventory|sensors?|pos|dispatch|status)\b"
        r"|실시간\s*(?:데이터|피드|스트림|재고|센서|결제|배차|상태)", re.I,
    )),
    ("internal_snapshot", re.compile(
        r"\b(?:internal|proprietary) (?:[\w]+ )?snapshots?\b|스냅샷", re.I,
    )),
)
_PROCEED = "확보한 데이터와 자동 수집한 공개 데이터로 진행합니다. 요청 중인 값은 준비될 때까지 입력에서 제외합니다."


def _category(gap: ServiceGap) -> OperatorDataCategory | None:
    if gap.data_category is not None:
        return gap.data_category
    # Older catalogs only carry descriptive text. Recognize explicit data-source needs.
    identity = gap.gap_id.replace("-", " ").replace("_", " ")
    evidence = "\n".join((identity, gap.description, gap.required_source or "", gap.resolution))
    for category, pattern in _LEGACY_CATEGORIES:
        if pattern.search(evidence):
            return category
    if gap.resolution == "service_operator":
        return "internal_snapshot"
    return None


def _entity_join_keys(ontology: ServiceOntology, gap: ServiceGap) -> list[str]:
    # A key from just one of several affected entities does not identify a shared join.
    candidates = [entity.key for entity in ontology.entities if entity.entity_id in gap.affected_entities]
    if not candidates:
        return []
    return [key for key in candidates[0] if all(key in other for other in candidates[1:])]


def _operator_action(category: OperatorDataCategory, source: str, timestamp: str, join_keys: list[str]) -> str:
    join_instruction = ""
    if not join_keys:
        join_instruction = " 연결할 엔터티와 공통 키를 먼저 확인해 주세요."
    if category == "external_api_credentials":
        return (
            f"{source}에 대한 읽기 권한을 발급하고 운영 환경의 비밀 저장소에 등록해 주세요. "
            f"연결 후 응답에 시간대가 포함된 {timestamp} 열과 필요한 연결 키가 있는지 확인해 주세요.{join_instruction}"
        )
    connection = {
        "realtime_stream": "이벤트 피드나 읽기 전용 API를 연결해 주세요",
        "internal_snapshot": "원본 스냅샷 테이블이나 읽기 전용 파일을 연결해 주세요",
        "historical_archive": "대상 기간의 원본 보관본을 연결하고, 값이 수정됐다면 발행 시각과 버전별 값도 제공해 주세요",
    }[category]
    return (
        f"{source}의 {connection}. 필요한 열과 {timestamp} 열을 제공해 주세요. "
        f"{timestamp}은 시간대를 포함한 ISO 8601 형식으로 제공하고, 실제 조회 가능 시각의 기준도 알려 주세요.{join_instruction}"
    )


def build_operator_requests(ontology: ServiceOntology) -> OperatorDataRequestBundle:
    """Classify verified public joins and unresolved provisioning needs."""
    joined = sorted(
        reference.reference_id for reference in ontology.external_references
        if reference.status == "joined" and reference.provenance_sha256 is not None
    )
    requests = []
    references = {reference.reference_id: reference for reference in ontology.external_references}
    for gap in ontology.gaps:
        category = _category(gap)
        if category is None or gap.reference_id in joined:
            continue
        blocked = sorted({*gap.blocks_tasks, *(
            action.action_id for action in ontology.actions if gap.gap_id in action.blocked_by_gaps
        )})
        reference = references.get(gap.reference_id)
        params = reference.parameters if reference is not None else None
        explicitly_global = params is not None and params.generic is not None and params.generic.join_key_columns == []
        keys = list(dict.fromkeys(gap.join_keys or ([] if explicitly_global else _entity_join_keys(ontology, gap))))
        timestamp = gap.required_timestamp_column or _TIME_COLUMNS[category]
        columns = list(dict.fromkeys([*keys, *gap.required_columns, timestamp]))
        source = gap.required_source or (reference.name if reference else None)
        source = source or (", ".join(gap.affected_entities) if gap.affected_entities else gap.gap_id)
        operator_action = _operator_action(category, source, timestamp, keys)
        if gap.failure_cause and params and params.date_start and params.date_end:
            operator_action += f" 요청 기간은 {params.date_start} ~ {params.date_end}입니다."
        requests.append(OperatorDataRequest(
            request_id=f"operator-{canonical_sha256([ontology.service_id, gap.gap_id])[:24]}",
            source_gap_id=gap.gap_id,
            reference_id=gap.reference_id,
            data_category=category,
            priority="blocking" if blocked else "high_value_enrichment",
            title=f"{source} · {_CATEGORY_LABELS[category]}",
            why_needed=gap.description,
            join_keys=keys,
            required_columns=columns,
            required_timestamp_column=timestamp,
            expected_cadence=gap.expected_cadence or _CADENCES[category],
            operator_action=operator_action,
            interim_behavior=(f"데이터가 준비될 때까지 해당 작업({', '.join(blocked)})을 보류합니다." if blocked else _PROCEED),
            failure_cause=gap.failure_cause,
        ))
    requests.sort(key=lambda request: request.priority != "blocking")
    if any(request.priority == "blocking" for request in requests):
        interim = "필수 데이터가 필요한 작업은 보류합니다. 그 밖의 작업은 확보한 데이터로 진행합니다."
    else:
        interim = _PROCEED if requests else "확보한 데이터와 자동 수집한 공개 데이터로 진행합니다."
    return OperatorDataRequestBundle(
        service_id=ontology.service_id, service_name=ontology.service_name,
        auto_enriched_public=joined, requests=requests, interim_behavior=interim,
    )


def _markdown_text(value: str) -> str:
    return re.sub(r"([\\`*_\[\]#~|])", r"\\\1", escape(" ".join(value.split()), quote=False))


def _markdown_code(value: str) -> str:
    text = " ".join(value.splitlines())
    if "`" not in text:
        return f"`{text}`"
    fence = "`" * (max(map(len, re.findall(r"`+", text))) + 1)
    return f"{fence} {text} {fence}"


def render_operator_requests(bundle: OperatorDataRequestBundle) -> str:
    """Render an action checklist for the service operator."""
    lines = [
        "# 운영자 데이터 요청서", "",
        f"서비스 **{_markdown_text(bundle.service_name)}**", "",
        f"대상은 이 서비스의 운용자입니다. 요청 {len(bundle.requests)}건입니다.", "",
        _markdown_text(bundle.interim_behavior), "",
        "## 자동 수집한 공개 데이터", "",
        ", ".join(f"`{reference}`" for reference in bundle.auto_enriched_public) or "이번에 연결한 공개 데이터가 없습니다.",
        "", "## 연결할 데이터", "",
    ]
    if not bundle.requests:
        lines.extend(["운용자가 제공할 데이터 요청이 없습니다.", ""])
    for request in bundle.requests:
        priority = "필수" if request.priority == "blocking" else "업무 개선"
        keys = ", ".join(map(_markdown_code, request.join_keys)) or "원본과 연결 키 확인 필요"
        trace_items = [f"요청 `{request.request_id}`"]
        if request.source_gap_id:
            trace_items.append(f"부족 항목 `{request.source_gap_id}`")
        if request.reference_id:
            trace_items.append(f"외부 출처 `{request.reference_id}`")
        failure = [f"- **자동 연결 실패 원인** {_markdown_text(request.failure_cause)}"] if request.failure_cause else []
        lines.extend([
            f"### {_markdown_text(request.title)}", "",
            f"- [ ] **{priority}** {_markdown_text(request.operator_action)}",
            f"- **필요한 이유** {_markdown_text(request.why_needed)}",
            *failure,
            f"- **연결 키** {keys}",
            f"- **필수 열** {', '.join(map(_markdown_code, request.required_columns))}",
            f"- **필수 시각 열** {_markdown_code(request.required_timestamp_column)}",
            f"- **제공 주기** {_markdown_text(request.expected_cadence)}",
            f"- **연결 전 처리** {_markdown_text(request.interim_behavior)}",
            f"- **추적 정보** {' · '.join(trace_items)}", "",
        ])
    return "\n".join(lines)


def write_operator_requests(bundle: OperatorDataRequestBundle, output_dir: str | Path) -> None:
    """Write the JSON and Korean Markdown request bundle as UTF-8."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "operator_data_requests.json": bundle.model_dump_json(indent=2) + "\n",
        "운영자_데이터_요청서.md": render_operator_requests(bundle),
    }
    with TemporaryDirectory(dir=output_dir) as directory:
        staging = Path(directory)
        for filename, content in files.items():
            (staging / filename).write_text(content, encoding="utf-8", newline="\n")
        for filename in files:
            (staging / filename).replace(output_dir / filename)
