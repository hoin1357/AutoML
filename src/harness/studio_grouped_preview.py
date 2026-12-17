"""Private Studio preview for an explicitly approved static combination of columns.

This adapter never calls the research pipeline or the referee. A source reservation
pins development intent; it is not permission to split, fit, deploy or score.
"""
from __future__ import annotations

from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ._artifact_io import json_bytes, read_artifact_bytes, read_json, require_plain
from .contracts.common import canonical_sha256
from .model_lab.orchestration.journal import atomic_json
from .studio_desktop import input_name

INTENT = "grouped-preview-intent.json"
BOUND = "grouped-preview-approval.json"
FROZEN = "grouped-preview-plan.json"
REASON = "grouped_source_freshness_unverified"


def _pin(path, content):
    """Never overwrite previous approval or plan, including on a concurrent retry."""
    try:
        with path.open("xb") as stream:
            stream.write(json_bytes(content))
    except FileExistsError:
        if read_json(path) != content:
            raise ValueError("grouped_preview_binding_changed") from None


def _raw(path):
    if not 0 < require_plain(path).st_size <= 70_000_000:
        raise ValueError("grouped_source_size_limit")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ask_for_approval(session, review, source):
    from .studio_composite_contract import approve_composite, composite_offer

    if (session.meta.get("config") or source.get("tables") or session.meta.get("source_profile")
            or session.meta.get("id") != session.project.name or source.get("id") != session.project.name):
        raise ValueError("grouped_preview_requires_single_unconfigured_table")
    offer = composite_offer(review, source)
    path = session.project / input_name(source)
    intent = {"schema_version": "studio-grouped-intent.v1", "review": review,
              "profile_sha256": canonical_sha256(source), "raw_sha256": _raw(path),
              "turn": session.state["turn"] + 1, "approval_sha256": offer["approval_sha256"]}
    _pin(session.project / INTENT, intent)
    session.state["messages"].append({"role": "assistant", "text": offer["text"]})
    answer = session.wait_for_reply()["text"]
    # Retain the actual user reply in Studio's own reply-N.json. Never send it to another model.
    session.state["messages"].append({"role": "user", "text": answer})
    approval = approve_composite(offer, answer)
    _pin(session.project / BOUND, approval)


def _verify(project, meta):
    from .studio_composite_contract import approve_composite, composite_offer

    intent = read_json(project / INTENT)
    source = meta["profile"]
    if (meta.get("config") or meta.get("source_profile") or source.get("tables") or meta["id"] != project.name
            or source.get("id") != project.name or canonical_sha256(source) != intent["profile_sha256"]
            or intent.get("schema_version") != "studio-grouped-intent.v1"
            or type(intent.get("turn")) is not int or intent["turn"] < 1):
        raise ValueError("grouped_preview_binding_changed")
    path = project / input_name(source)
    if _raw(path) != intent["raw_sha256"]:
        raise ValueError("grouped_preview_source_changed")
    offer = composite_offer(intent["review"], source)
    approved = approve_composite(offer, read_json(project / f"reply-{intent['turn']}.json")["text"])
    if approved != read_json(project / BOUND) or approved["approval_sha256"] != intent["approval_sha256"]:
        raise ValueError("grouped_preview_binding_changed")
    return path, approved, intent["raw_sha256"]


def complete_preview(session, attempts):
    """Validate and summarize the approved source; never create even an evaluation partition."""
    from .composite_units import preview_group_geometry
    from .grouped_source_ledger import canonical_source_identity, reserve_grouped_source
    from .model_lab.referee import _ledger
    from .pipeline import _empty_usage, _stage

    project = session.project
    path, approved, raw = _verify(project, session.meta)
    terms = approved["terms"]
    fields, target = terms["group_fields"], terms["target"]
    # A local writer can replace the staged file while processing. Validate both passes over
    # one read-only-in-practice snapshot, not two successive opens of a mutable user input.
    with TemporaryDirectory(dir=project) as tmp:
        snapshot = Path(tmp) / ("source" + path.suffix)
        content = read_artifact_bytes(path, limit=70_000_000)
        if sha256(content).hexdigest() != raw:
            raise ValueError("grouped_preview_source_changed")
        snapshot.write_bytes(content)
        del content
        identity = canonical_source_identity(snapshot, target_column=target, expected_raw_sha256=raw)
        session.remaining()
        shape = preview_group_geometry(snapshot, fields, target=target, excluded=terms["excluded_fields"])
    # Only inert, bounded aggregate counts and a key version belong in the local plan.
    counts = {key: shape[key] for key in ("row_count", "unit_count", "repeated_row_count")}
    if (any(type(v) is not int or v < 0 for v in counts.values())
            or not 2 <= counts["unit_count"] <= counts["row_count"]
            or counts["repeated_row_count"] != counts["row_count"] - counts["unit_count"]):
        raise ValueError("grouped_preview_invalid_geometry")
    policy = {"version": "grouped-preview.v1", "scope": "static_recorded_combinations_only",
              "key_version": shape["key_version"], "split": None, "folds": None, "training": False,
              "confirmation": False, "official": False}
    if (identity.row_count != counts["row_count"] or terms["key_version"] != shape["key_version"]
            or _raw(path) != raw):
        raise ValueError("grouped_preview_source_changed")
    session.remaining()  # Includes cancellation and elapsed budget after potentially lengthy local reads.
    output = project / "run"
    output.mkdir(exist_ok=False)
    summary = {"schema_version": "pipeline-summary.v1", "status": "running", "stages": {},
               "llm_usage": {"total": _empty_usage(), "by_schema": {}}}
    with _stage(summary, "intake", output / "grouped-preview", prior_attempts=attempts):
        reservation = reserve_grouped_source(_ledger(), identity, group_columns=fields,
                                             split_policy_sha256=canonical_sha256(policy),
                                             approval_sha256=approved["approval_sha256"])
        frozen = {"schema_version": "studio-grouped-preview.v1", "approval_sha256": approved["approval_sha256"],
                  "source_sha256": reservation.source_sha256, "plan_sha256": reservation.plan_sha256,
                  "policy": policy, "counts": counts}
        _pin(project / FROZEN, frozen)
        summary.update(status="grouped_preview_only", grouped_preview=counts, deployment_recommendation=None,
                       holdout={"status": "skipped", "reason": REASON})
    session.state["messages"].append({"role": "assistant", "text": (
        f"승인한 열 조합으로 전체 {counts['row_count']}행에서 서로 다른 조합 {counts['unit_count']}개를 확인했어요. "
        "이전 평가 자료와 겹치지 않는지 확인할 수 없어 여기까지는 개발용 미리보기예요. "
        "데이터 분할, 모델 학습, 독립평가, 예측은 하지 않았어요.")})
