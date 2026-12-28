"""Invented stage-2 composition only; not a live combined launch or score.

The host glue below is deliberately a test fixture, not a production route.
It drives the actual app-authored metadata mailbox, independently verifies its
settled evidence, and passes only the accepted plan into the synthetic-only
hardened evaluator. No publisher, provider, real source or existing store is
used. The final authority check is metadata-only: never claim/launch/score.
"""
from dataclasses import asdict
import csv
import io
import json
from threading import Thread
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
from harness.broker.dot_combined_planning_transport import DotCombinedPlanningTransport
from harness.combined_assessment_authority import (
    CombinedPlanningAuthority, CombinedAssessmentHostAuthority, CombinedScopeLock,
    combined_authority_json, combined_authority_from_json,
)
from harness.contracts.common import canonical_sha256
from harness.evaluator_failure import EvaluatorProcessFailure
from harness.model_lab import app_evaluator_process as process, declarative_source_vault as vault
from harness.model_lab.declarative_combined_plan import (
    CombinedPlanRejected, CombinedPublisherDescriptor, verify_combined_admission_evidence,
)
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_source_intake import NormalizationPlan, normalize_development_csv
from harness.source_intake_reservation import ApprovedSource, CombinedIntakeState, SourceIntakeReceipt
from test_app_evaluator_process import provision

pytestmark = pytest.mark.local_contract
_GOAL = "Compare an invented same-observation result from an available measurement."
_MODEL, _EFFORT = "gpt-6.2-astra", "ultra"
_MARKER = "INVENTED_PRIVATE_OBSERVATION_MARKER_"
_REJECTED_TEXT = "INVENTED_DISCARDED_PLAN_TEXT"


def _case(strategy="position_hash"):
    group = strategy == "group_hash"
    descriptor = CombinedPublisherDescriptor.model_validate({
        "schema_version": "combined-publisher-descriptor.v2", "table_id": "input",
        "columns": [
            {"name": "observation_id", "role": "key", "data_type": "integer", "unit": None},
            {"name": "group_code", "role": "group", "data_type": "text", "unit": None},
            {"name": "measurement", "role": "input", "data_type": "number", "unit": None},
            {"name": "result", "role": "outcome", "data_type": "number", "unit": None},
            {"name": "record_marker", "role": "metadata", "data_type": "text", "unit": None},
        ],
        "documented_grain_keys": [["observation_id"]],
        "documented_group_keys": [["group_code"]],
        "observation_description": "Each row describes one invented measured observation.",
        "documented_independence_basis": {
            "kind": "group_dependence_documented" if group else "separate_observations_documented",
            "description": "Invented documentation requires independent groups." if group else
                "Invented documentation specifies independently recorded observations.",
        },
    })
    names = tuple(column.name for column in descriptor.columns)
    normalization = NormalizationPlan("csv_headerless", names, expected_rows=60)
    source = ApprovedSource("synthetic:composition-family", "synthetic:composition-edition",
        ("synthetic:composition-alias",), "https://publisher.example/invented-combined.csv",
        descriptor.descriptor_sha256, normalization.digest)
    scope = sha256(b"invented preapproved application scope")
    planning = CombinedPlanningAuthority(source_binding_sha256=source.binding_sha256,
        descriptor_sha256=descriptor.descriptor_sha256, accepted_goal_sha256=canonical_sha256(_GOAL),
        approved_scope_sha256=scope, model=_MODEL, effort=_EFFORT, max_calls=12,
        max_seconds=90, max_response_bytes=16384)
    proposal = {"action": "propose", "reason": "Invented choice within the approved scope.", "plan": {
        "schema_version": "combined-outer-split-plan.v1", "task": "regression", "target_col": "result",
        "grain_columns": ["observation_id"], "row_grain_table": None,
        "strategy": strategy, "group_cols": ["group_code"] if group else [],
        "fraction_numerator": 1, "fraction_denominator": 5, "seed": 817,
        "decision_time": "Before the same observation result", "prediction_horizon": "Same observation",
        "rationale": "Invented grouping is documented." if group else "Invented rows have documented independence.",
    }}
    return descriptor, normalization, source, planning, proposal


def _invented_body():
    # Built only by the test, after pre-body planning. Distinct canaries allow
    # verification of the exact hidden population rather than a guessed sample.
    output = io.StringIO(newline="")
    csv.writer(output, lineterminator="\n").writerows(
        [str(i), f"invented-group-{i//10}", str(i), str(2*i+1), f"{_MARKER}{i:02d}."] for i in range(60))
    return output.getvalue().encode()


def _planning_run(mailbox, descriptor, planning, replies, *, tamper=False):
    relay = DotCombinedPlanningTransport(mailbox, descriptor=descriptor, accepted_goal=_GOAL,
        combined_planning_authority_sha256=planning.planning_authority_sha256,
        model=planning.model, reasoning_effort=planning.effort, max_calls=planning.max_calls,
        max_seconds=planning.max_seconds, max_response_bytes=planning.max_response_bytes)
    results, errors, seen = [], [], []

    def run():
        try:
            results.append(relay.run())
        except BaseException as error:
            errors.append(error)

    thread = Thread(target=run, daemon=True)
    thread.start()
    deadline = monotonic() + 12
    while thread.is_alive() and monotonic() < deadline:
        for path in mailbox.glob("*/request.json"):
            if path in seen:
                continue
            assert len(seen) < len(replies), "Unexpected additional pre-body role call"
            request = json.loads(path.read_bytes())
            payload = json.loads(request["messages"][1][1])
            assert request["schema_name"] == "CombinedSourceAdmissionProposal"
            assert payload["publisher_descriptor"] == descriptor.model_dump(mode="json")
            assert payload["accepted_goal"] == _GOAL
            assert payload["capabilities"]["source_access_authorized"] is False
            assert payload["capabilities"]["official_evaluation_authorized"] is False
            assert _MARKER not in request["agent_message"] and _REJECTED_TEXT not in request["agent_message"]
            assert "publisher.example" not in request["agent_message"]
            assert planning.source_binding_sha256 not in request["agent_message"]
            raw = json.dumps(replies[len(seen)], ensure_ascii=False)
            reply = {"request_id": request["request_id"],
                "request_sha256": "0"*64 if tamper else request["request_sha256"], "raw_response": raw}
            write_atomic_bytes(path.parent/"response.json", json_bytes(reply))
            seen.append(path)
        sleep(.01)
    thread.join(2)
    assert not thread.is_alive(), "Invented mailbox did not settle"
    if errors:
        raise errors[0]
    assert len(results) == 1
    return relay, results[0], seen


def _verified_packet(result, paths, descriptor, planning):
    attempt = result.attempts[-1]
    path = paths[-1]
    assert path.parent.name == attempt.request_id
    wires = {f"{part}_json": (path.parent/f"{part}.json").read_bytes()
        for part in ("request", "response", "diagnostic")}
    for name, raw in wires.items():
        assert sha256(raw) == getattr(attempt, name.removesuffix("_json") + "_file_sha256")
    args = dict(descriptor=descriptor, accepted_goal=_GOAL, attempt_ordinal=attempt.ordinal,
        previous_validation_error=result.attempts[-2].reason if len(result.attempts) > 1 else None,
        expected_planning_authority_sha256=planning.planning_authority_sha256,
        expected_model=planning.model, expected_effort=planning.effort, **wires)
    evidence = verify_combined_admission_evidence(**args)
    assert evidence.receipt == result.evidence.receipt
    assert evidence.proposal == result.evidence.proposal
    assert evidence.role_evidence_sha256 == result.evidence.role_evidence_sha256
    assert evidence.receipt["descriptor_sha256"] == descriptor.descriptor_sha256
    assert evidence.receipt["accepted_goal_sha256"] == planning.accepted_goal_sha256
    assert evidence.receipt["provider_verified"] is False
    assert evidence.receipt["source_access_authorized"] is False
    assert evidence.receipt["official_access_authorized"] is False
    return evidence, args


def _fixture_admit(child, result, paths, descriptor, normalization, source, planning, fixture_bytes):
    """Test glue: not a production grant. No rejected/deferred acquisition."""
    if not result.ready_for_admission_review:
        return None
    evidence, _ = _verified_packet(result, paths, descriptor, planning)
    proposal = evidence.proposal
    assert proposal.action == "propose" and proposal.plan is not None
    return child.acquire_combined_fixture(source, normalization, descriptor, proposal,
        pinned_source_binding_sha256=planning.source_binding_sha256,
        pinned_plan_sha256=proposal.plan.plan_sha256, role_evidence_sha256=evidence.role_evidence_sha256,
        approved_publisher_host="publisher.example", fixture_bytes=fixture_bytes)


def _legacy_intake(root, registry):
    # A real v1 synthetic child admission into the same pinned store, then
    # exercise it again after v2. This is not a new real data assessment.
    raw = b"1,2\n3,4\n"
    normalization = NormalizationPlan("csv_headerless", ("x", "y"), 2)
    source = ApprovedSource("synthetic:legacy-composition", "synthetic:1", (),
        "https://publisher.example/invented-legacy.csv", sha256(b"legacy metadata"), normalization.digest)
    with process.AppEvaluatorProcess(root/"legacy", registry, fixture_only=True) as child:
        receipt = child.acquire(source, normalization, pinned_source_binding_sha256=source.binding_sha256,
            approved_publisher_host="publisher.example", fixture_bytes=raw)
    assert type(receipt) is SourceIntakeReceipt
    expected = sha256(("source-intake-receipt-v1\0" + json.dumps(asdict(receipt), sort_keys=True,
        separators=(",", ":"), ensure_ascii=False)).encode())
    assert receipt.receipt_sha256 == expected
    return receipt, expected


@pytest.mark.parametrize("strategy", ["position_hash", "group_hash"])
def test_metadata_mailbox_verified_fixture_child_and_inactive_authority(tmp_path, monkeypatch, strategy):
    pytest.importorskip("cryptography")
    root, registry, store, conf, final = provision(tmp_path)
    legacy, legacy_digest = _legacy_intake(root, registry)
    descriptor, normalization, source, planning, proposal = _case(strategy)
    invalid = json.loads(json.dumps(proposal))
    invalid["plan"]["target_col"] = _REJECTED_TEXT
    started = monotonic()
    relay, result, paths = _planning_run(tmp_path/"prebody-mailbox", descriptor, planning, [invalid, proposal])
    assert result.status == "plan_accepted" and result.calls_consumed == 2
    assert result.remaining_calls == planning.max_calls - 2 and result.remaining_seconds > 0
    assert not result.provider_verified and not result.source_access_authorized and not result.official_evaluation_authorized
    evidence, evidence_args = _verified_packet(result, paths, descriptor, planning)
    assert evidence.proposal.model_dump(mode="json") == proposal
    assert evidence.receipt["plan_sha256"] == evidence.proposal.plan.plan_sha256
    with pytest.raises(CombinedPlanRejected):
        verify_combined_admission_evidence(**{**evidence_args, "accepted_goal": "Another invented goal."})
    with pytest.raises(CombinedPlanRejected):
        verify_combined_admission_evidence(**{**evidence_args, "expected_planning_authority_sha256": "9"*64})
    assert store.state_combined(source, plan_sha256=evidence.proposal.plan.plan_sha256,
        role_evidence_sha256=evidence.role_evidence_sha256) == CombinedIntakeState("unattempted")
    # The protected fixture is first constructed here, not during any request.
    raw = _invented_body()
    normalized = normalize_development_csv(raw, normalization)
    expected = derive_combined_static_partitions(normalized, evidence.proposal.plan,
        expected_source_sha256=sha256(normalized), expected_plan_sha256=evidence.proposal.plan.plan_sha256,
        source_binding_sha256=source.binding_sha256, role_evidence_sha256=evidence.role_evidence_sha256)
    held_markers = [row[-1] for row in list(csv.reader(io.StringIO(expected.holdout_csv.decode())))[1:]]
    assert held_markers
    captured = []
    exchange = process._exchange

    def capture(pipe, command, timeout):
        reply = exchange(pipe, command, timeout)
        if command["command"] == "acquire_combined_fixture":
            captured.append(reply)
        return reply

    monkeypatch.setattr(process, "_exchange", capture)
    with process.AppEvaluatorProcess(root/"combined", registry, fixture_only=True) as child:
        assert child.boundary["non_dumpable"] and child.boundary["core_dumps_disabled"]
        admitted = _fixture_admit(child, result, paths, descriptor, normalization, source, planning, raw)
        receipt = admitted.receipt
        assert admitted.development_csv == expected.development_csv
        assert receipt.derivation == expected.derivation
        assert receipt.normalized_sha256 == sha256(normalized) != receipt.holdout_sha256
        assert receipt.holdout_sha256 == sha256(expected.holdout_csv)
        assert receipt.raw_sha256 == sha256(raw)
        assert store.verify_combined_receipt(receipt) == receipt.receipt_sha256
        assert captured == [{"status": "ok", "receipt": json.loads(json.dumps(asdict(receipt))),
            "development": process._encode(expected.development_csv)}]
        artifact = (root/"combined"/"source.sealed").read_bytes()
        assert artifact.startswith(vault._COMBINED_MAGIC) and sha256(artifact) == receipt.custody_artifact_sha256
        assert set(p.name for p in (root/"combined").iterdir()) == {"source.sealed", "source_receipt.json"}
        for marker in held_markers:
            assert marker.encode() not in admitted.development_csv
            assert marker.encode() not in artifact and marker not in json.dumps(captured)
            assert all(marker not in p.read_text() for p in paths)
        # Build the inactive authority from real fixture custody, not an invented receipt.
        elapsed = monotonic() - started
        authority = CombinedAssessmentHostAuthority(draft_id="1"*32, project_id="1"*32,
            upload_sha256=sha256(admitted.development_csv), development_sha256=sha256(admitted.development_csv),
            approved_scope_sha256=planning.approved_scope_sha256, receipt=receipt,
            holdout_alias_digests=tuple(sorted({receipt.raw_sha256, receipt.normalized_sha256})),
            intake_store_id=store.store_id, confirmation_store_id=conf.store_id, final_store_id=final.store_id,
            planning=planning, scope_lock=CombinedScopeLock.from_plan_descriptor(plan=evidence.proposal.plan, descriptor=descriptor),
            plan_sha256=evidence.proposal.plan.plan_sha256,
            role_evidence_sha256=evidence.role_evidence_sha256, admission_calls=result.calls_consumed,
            admission_elapsed_seconds=elapsed, final_capable=True)
        assert combined_authority_from_json(combined_authority_json(authority)) == authority
        assert authority.max_calls == result.remaining_calls and authority.max_seconds < planning.max_seconds
        _verify_inactive_authority(authority, registry, evidence, evidence_args, elapsed)
        # This stage must not grant a combined claim, worker or evaluation.
        with pytest.raises(EvaluatorProcessFailure, match="confirm"):
            child._call({"command":"confirm"})
    with process.AppEvaluatorProcess(root/"replay", registry, fixture_only=True) as child:
        with pytest.raises(EvaluatorProcessFailure, match="acquire"):
            _fixture_admit(child, result, paths, descriptor, normalization, source, planning, raw)
    assert not (root/"replay"/"source.sealed").exists()
    assert store.verify_combined_receipt(receipt) == receipt.receipt_sha256
    assert store.verify_receipt(legacy) == legacy_digest
    with pytest.raises(ValueError):
        store.reserve(source)  # v1 cannot reinterpret this combined family
    with pytest.raises(ValueError):
        relay.run()


@pytest.mark.parametrize("mode", ["defer", "invalid_envelope", "schema_exhausted"])
def test_deferred_or_invalid_prebody_role_never_reaches_fixture_acquisition(tmp_path, mode):
    descriptor, normalization, source, planning, proposal = _case()
    if mode == "defer":
        replies = [{"action": "defer", "plan": None, "reason": "Invented purpose unresolved."}]
        expected_status = "deferred"
    elif mode == "invalid_envelope":
        replies = [proposal]
        expected_status = "transport_failed"
    else:
        invalid = json.loads(json.dumps(proposal))
        invalid["plan"]["target_col"] = _REJECTED_TEXT
        replies = [invalid]*3
        expected_status = "plan_recovery_exhausted"
    relay, result, paths = _planning_run(tmp_path/"prebody-mailbox", descriptor, planning, replies,
        tamper=(mode == "invalid_envelope"))
    assert result.status == expected_status and not result.ready_for_admission_review

    class NeverAcquire:
        def acquire_combined_fixture(self, *args, **kwargs):
            pytest.fail("A rejected or deferred plan reached source acquisition")

    # No fixture body is materialized when the metadata stage fails.
    assert _fixture_admit(NeverAcquire(), result, paths, descriptor, normalization, source, planning, None) is None
    with pytest.raises(ValueError):
        relay.run()


def _verify_inactive_authority(authority, registry, evidence, evidence_args, elapsed):
    from harness.combined_assessment_authority import verify_combined_authority

    _, conf, final = registry._ledgers()

    def counts():
        with registry._transaction(False) as db:
            host = db.execute("SELECT COUNT(*) FROM authorities").fetchone()[0]
        values = [host]
        for ledger in (conf, final):
            with ledger._transaction(False) as db:
                values.append(db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0])
        return tuple(values)

    assert counts() == (0, 0, 0)
    options = {key: evidence_args[key] for key in ("descriptor", "accepted_goal", "previous_validation_error",
        "request_json", "response_json", "diagnostic_json")}
    options.update(registry=registry, expected_authority_sha256=authority.authority_sha256,
        expected_planning_authority_sha256=authority.planning.planning_authority_sha256,
        observed_admission_calls=authority.admission_calls, observed_admission_elapsed_seconds=elapsed)
    assert evidence.role_evidence_sha256 == authority.role_evidence_sha256
    assert verify_combined_authority(authority, **options) == authority.authority_sha256
    # Verification can be repeated for diagnostics, never as a launch claim.
    assert verify_combined_authority(authority, **options) == authority.authority_sha256
    with pytest.raises(ValueError):
        verify_combined_authority(authority, **{**options, "accepted_goal": "Different invented goal."})
    with pytest.raises(ValueError):
        verify_combined_authority(authority, **{**options, "observed_admission_calls": authority.admission_calls-1})
    diagnostic = json.loads(options["diagnostic_json"])
    diagnostic["provider_verified"] = True
    with pytest.raises(ValueError):
        verify_combined_authority(authority, **{**options, "diagnostic_json": json_bytes(diagnostic)})
    assert counts() == (0, 0, 0)
