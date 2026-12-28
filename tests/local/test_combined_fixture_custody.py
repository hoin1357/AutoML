"""Stage-2 combined custody fixtures only: invented CSV and disposable stores."""
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest

from harness.evaluator_failure import EvaluatorProcessFailure
from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation
from harness.model_lab import declarative_source_intake as intake, declarative_source_vault as vault
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor, CombinedSourceAdmissionProposal
from harness.source_intake_reservation import ApprovedSource, CombinedIntakeState, SourceIntakeLedger


def _sha(raw):
    return sha256(raw).hexdigest()


def _fixture(name="one"):
    columns = ("obs_code", "measurement", "outcome")
    descriptor = CombinedPublisherDescriptor.model_validate(dict(schema_version="combined-publisher-descriptor.v2",
        table_id="input", columns=[
            dict(name="obs_code", data_type="text", role="key", unit=None),
            dict(name="measurement", data_type="integer", role="input", unit=None),
            dict(name="outcome", data_type="integer", role="outcome", unit=None)],
        documented_grain_keys=[["obs_code"]], documented_group_keys=[],
        observation_description="Each synthetic record is a separate observation.",
        documented_independence_basis={"kind":"separate_observations_documented",
            "description":"Invented observations were generated separately."}))
    proposal = CombinedSourceAdmissionProposal.model_validate(dict(action="propose", reason="Invented fixture intent.",
        plan=dict(schema_version="combined-outer-split-plan.v1", task="regression", target_col="outcome",
            grain_columns=["obs_code"], row_grain_table=None, strategy="position_hash", group_cols=[],
            fraction_numerator=1, fraction_denominator=5, seed=19, decision_time="At the observation.",
            prediction_horizon="Same observation.", rationale="Independent synthetic observations.")))
    # Headerless and CRLF so raw/full/slice digests have unambiguous roles.
    raw = "".join(f"invented-observation-{i:04},{i},{2*i+3}\r\n" for i in range(100)).encode()
    normalizer = intake.NormalizationPlan("csv_headerless", columns, expected_rows=100, expected_raw_sha256=_sha(raw))
    source = ApprovedSource(f"synthetic:family-{name}", "synthetic:edition-1", (f"synthetic:alias-{name}",),
        f"https://example.invalid/{name}.csv", descriptor.descriptor_sha256, normalizer.digest)
    return dict(source=source, descriptor=descriptor, proposal=proposal, normalization=normalizer,
        pinned_source_binding_sha256=source.binding_sha256, pinned_plan_sha256=proposal.plan.plan_sha256,
        role_evidence_sha256=_sha(b"invented example role evidence, no provider"), approved_publisher_host="example.invalid",
        fixture_bytes=raw)


def _pins(case):
    return dict(plan_sha256=case["pinned_plan_sha256"], role_evidence_sha256=case["role_evidence_sha256"])


def _setup(tmp_path, case=None, name="evaluator"):
    pytest.importorskip("cryptography")
    case = _fixture() if case is None else case
    root = tmp_path/name
    root.mkdir(mode=0o700)
    ledger = SourceIntakeLedger.initialize(root/"intake.sqlite")
    return dict(**case, intake_ledger=ledger, pinned_store_id=ledger.store_id,
                evaluator_key=bytes(range(32)), sealed_destination=root/"source.sealed")


def _expected(case):
    # Invented test fixture only; never used by the acquisition implementation.
    full = intake._normalize(case["fixture_bytes"], case["normalization"])
    return derive_combined_static_partitions(full, case["proposal"].plan, expected_source_sha256=_sha(full),
        expected_plan_sha256=case["pinned_plan_sha256"], source_binding_sha256=case["source"].binding_sha256,
        role_evidence_sha256=case["role_evidence_sha256"])


def test_combined_fixture_normalizes_once_after_reserve_and_releases_dev_after_commit(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    expected = _expected(args)
    store, source = args["intake_ledger"], args["source"]
    normalize, derive, persist, commit = intake._normalize, intake.derive_combined_static_partitions, intake._store_sealed, store.commit_combined
    traced = []
    def reserved():
        assert store.state_combined(source, **_pins(args)) == CombinedIntakeState("reserved")
    def normalize_once(*a, **k):
        reserved()
        traced.append("normalize")
        return normalize(*a, **k)
    def derive_once(*a, **k):
        reserved()
        traced.append("derive")
        return derive(*a, **k)
    def write_once(path, artifact):
        reserved()
        traced.append("persist")
        assert artifact.startswith(vault._COMBINED_MAGIC)
        assert args["fixture_bytes"] not in artifact and expected.holdout_csv not in artifact
        return persist(path, artifact)
    def commit_once(*a, **k):
        reserved()
        traced.append("commit")
        assert args["sealed_destination"].is_file()
        assert _sha(args["sealed_destination"].read_bytes()) == k["custody_artifact_sha256"]
        return commit(*a, **k)
    monkeypatch.setattr(intake, "_normalize", normalize_once)
    monkeypatch.setattr(intake, "derive_combined_static_partitions", derive_once)
    monkeypatch.setattr(intake, "_store_sealed", write_once)
    monkeypatch.setattr(store, "commit_combined", commit_once)
    monkeypatch.setattr(intake, "_fetch_exact", lambda *_:pytest.fail("No external retrieval in fixture mode"))
    admitted = intake.acquire_combined_fixture(**args)
    assert set(vars(admitted)) == {"receipt", "development_csv"}
    assert admitted.development_csv == expected.development_csv
    assert admitted.receipt.derivation == expected.derivation
    assert admitted.receipt.raw_sha256 == _sha(args["fixture_bytes"])
    assert store.state_combined(source, **_pins(args)) == CombinedIntakeState("committed", admitted.receipt)
    assert traced == ["normalize","derive","persist","commit"]
    with pytest.raises(ValueError):
        intake.acquire_combined_fixture(**args)
    assert traced == ["normalize","derive","persist","commit"]


@pytest.mark.parametrize("bad", ["plan-pin","source-pin","evidence","descriptor","defer","normalizer-columns","actual-identity"])
def test_combined_invalid_prebody_authority_never_consumes_reservation(tmp_path, monkeypatch, bad):
    args = _setup(tmp_path)
    monkeypatch.setattr(intake, "_normalize", lambda *_:pytest.fail("No body normalization"))
    if bad == "plan-pin":
        args["pinned_plan_sha256"] = "1"*64
    elif bad == "source-pin":
        args["pinned_source_binding_sha256"] = "1"*64
    elif bad == "evidence":
        args["role_evidence_sha256"] = "bad"
    elif bad == "descriptor":
        args["descriptor"] = CombinedPublisherDescriptor.model_validate({
            **args["descriptor"].model_dump(mode="json"), "documented_grain_keys":[]})
    elif bad == "defer":
        args["proposal"] = CombinedSourceAdmissionProposal.model_validate(dict(action="defer", plan=None, reason="No decision."))
    elif bad == "normalizer-columns":
        args["normalization"] = replace(args["normalization"], columns=("measurement","obs_code","outcome"))
        args["source"] = replace(args["source"], normalization_sha256=args["normalization"].digest)
        args["pinned_source_binding_sha256"] = args["source"].binding_sha256
    else:
        args["source"] = replace(args["source"], family="not-a-synthetic-family")
        args["pinned_source_binding_sha256"] = args["source"].binding_sha256
    with pytest.raises(ValueError):
        intake.acquire_combined_fixture(**args)
    # Check store directly with its fixture's original valid pins.
    assert args["intake_ledger"].state_combined(args["source"], **_pins(_fixture())) == CombinedIntakeState("unattempted")
    assert not args["sealed_destination"].exists()


@pytest.mark.parametrize("stage", ["normalize","derive","persist"])
def test_combined_postreservation_failure_spends_without_dev_release(tmp_path, monkeypatch, stage):
    args = _setup(tmp_path)
    def fail(*_, **__):
        assert args["intake_ledger"].state_combined(args["source"], **_pins(args)).status == "reserved"
        raise ValueError("invented internal failure")
    monkeypatch.setattr(intake, {"normalize":"_normalize","derive":"derive_combined_static_partitions",
                                "persist":"_store_sealed"}[stage], fail)
    with pytest.raises(ValueError, match="no further body retrieval"):
        intake.acquire_combined_fixture(**args)
    assert args["intake_ledger"].state_combined(args["source"], **_pins(args)) == CombinedIntakeState("closed_without_receipt")
    with pytest.raises(ValueError):
        intake.acquire_combined_fixture(**args)


def test_combined_preflight_failure_does_not_spend(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    monkeypatch.setattr(intake, "verify_vault_available", lambda *_: (_ for _ in ()).throw(RuntimeError("invented preflight failure")))
    with pytest.raises(RuntimeError):
        intake.acquire_combined_fixture(**args)
    assert args["intake_ledger"].state_combined(args["source"], **_pins(args)) == CombinedIntakeState("unattempted")


def test_combined_commit_readback_loss_never_releases_dev_and_attempt_remains_spent(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    store = args["intake_ledger"]
    verify = store.verify_combined_receipt
    def lose_reply(*a, **k):
        assert store.state_combined(args["source"], **_pins(args)).status == "committed"
        raise RuntimeError("invented reply loss")
    monkeypatch.setattr(store, "verify_combined_receipt", lose_reply)
    with pytest.raises(ValueError, match="no further body retrieval"):
        intake.acquire_combined_fixture(**args)
    receipt = store.state_combined(args["source"], **_pins(args)).receipt
    assert verify(receipt) == receipt.receipt_sha256  # metadata only
    with pytest.raises(ValueError):
        intake.acquire_combined_fixture(**args)


def test_unknown_alias_full_body_collision_never_releases_second_dev(tmp_path):
    args = _setup(tmp_path)
    first = intake.acquire_combined_fixture(**args)
    second_case = _fixture("other")
    second = dict(args | second_case, sealed_destination=args["sealed_destination"].with_name("second.sealed"))
    assert second["source"].binding_sha256 != args["source"].binding_sha256
    with pytest.raises(ValueError, match="no further body retrieval"):
        intake.acquire_combined_fixture(**second)
    assert args["intake_ledger"].state_combined(second["source"], **_pins(second)).status == "closed_without_receipt"
    assert args["intake_ledger"].verify_combined_receipt(first.receipt) == first.receipt.receipt_sha256


def _judge_context(args, receipt, monkeypatch):
    ledger = CustodyLedger.initialize(args["sealed_destination"].parent/"final.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", ledger.store_id)
    aliases = tuple(sorted({receipt.raw_sha256, receipt.normalized_sha256}))
    source = receipt.source
    custody = CustodyContext(ledger, source.family, source.edition, source.aliases, aliases)
    frozen = FrozenEvaluation(source.family, source.edition, source.aliases, receipt.holdout_sha256,
        "1"*64, "2"*64, "3"*64, "4"*64, aliases)
    kwargs = dict(artifact=args["sealed_destination"].read_bytes(), key=args["evaluator_key"],
        intake_ledger=args["intake_ledger"], intake_receipt=receipt,
        final_custody=custody, frozen_binding=frozen, final_attempt_id="f"*32)
    return ledger, frozen, kwargs


def test_combined_vault_opens_only_held_section_after_exact_final_reservation(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    expected = _expected(args)
    result = intake.acquire_combined_fixture(**args)
    ledger, frozen, kwargs = _judge_context(args, result.receipt, monkeypatch)
    cipher = vault._cipher
    calls = []
    class HeldOnlyCipher:
        def __init__(self, key):
            self.cipher = cipher(key)
        def decrypt(self, nonce, encrypted, aad):
            assert ledger.state(frozen).status == "reserved"
            assert aad.endswith(vault._HELD_SECTION)
            assert not aad.endswith(vault._RAW_SECTION)
            calls.append(True)
            return self.cipher.decrypt(nonce, encrypted, aad)
    monkeypatch.setattr(vault, "_cipher", HeldOnlyCipher)
    with pytest.raises(ValueError, match="reservation"):
        vault.open_committed_combined_holdout(**kwargs)
    assert calls == []
    attempt = ledger.reserve(frozen)
    with pytest.raises(ValueError, match="reservation"):
        vault.open_committed_combined_holdout(**kwargs)  # wrong attempt
    assert calls == []
    kwargs["final_attempt_id"] = attempt
    assert vault.open_committed_combined_holdout(**kwargs) == expected.holdout_csv
    assert calls == [True]
    ledger.finish(frozen, attempt)
    with pytest.raises(ValueError, match="reservation"):
        vault.open_committed_combined_holdout(**kwargs)
    assert calls == [True]


def test_combined_vault_receipt_alias_ciphertext_and_key_tamper_rejected(tmp_path, monkeypatch):
    args = _setup(tmp_path)
    expected = _expected(args)
    result = intake.acquire_combined_fixture(**args)
    ledger, frozen, kwargs = _judge_context(args, result.receipt, monkeypatch)
    kwargs["final_attempt_id"] = ledger.reserve(frozen)
    artifact = kwargs["artifact"]
    for offset in (0, len(vault._COMBINED_MAGIC)+4, len(artifact)//2, len(artifact)-1):
        tampered = artifact[:offset]+bytes([artifact[offset]^1])+artifact[offset+1:]
        with pytest.raises(ValueError):
            vault.open_committed_combined_holdout(**(kwargs|{"artifact":tampered}))
    for change in ({"key":b"z"*32},
                   {"frozen_binding":replace(frozen, holdout_sha256=result.receipt.normalized_sha256,
                       holdout_alias_digests=(result.receipt.raw_sha256,))},
                   {"intake_receipt":replace(result.receipt, custody_artifact_sha256="e"*64)},
                   {"intake_receipt":replace(result.receipt, derivation=replace(result.receipt.derivation,
                       holdout_membership_sha256="f"*64))}):
        with pytest.raises(ValueError):
            vault.open_committed_combined_holdout(**(kwargs|change))
    with pytest.raises(ValueError):
        vault.open_committed_source(artifact=artifact, key=args["evaluator_key"], intake_ledger=args["intake_ledger"],
                                    intake_receipt=result.receipt)
    # A legitimate isolated test read still opens the exact derived slice.
    assert vault.open_committed_combined_holdout(**kwargs) == expected.holdout_csv
    ledger.finish(frozen, kwargs["final_attempt_id"])


def test_combined_vault_authenticates_held_section_even_if_bad_ciphertext_was_pinned(tmp_path, monkeypatch):
    # Invented incoherent custody injected to test AEAD defense in depth.
    args = _setup(tmp_path)
    store, source = args["intake_ledger"], args["source"]
    parts = _expected(args)
    attempt = store.reserve_combined(source, **_pins(args))
    sealed = vault.seal_combined_source(raw_bytes=args["fixture_bytes"], holdout_bytes=parts.holdout_csv,
        derivation=parts.derivation, key=args["evaluator_key"], source_binding_sha256=source.binding_sha256,
        intake_attempt_id=attempt)
    bad = sealed.artifact[:-1]+bytes([sealed.artifact[-1]^1])
    args["sealed_destination"].write_bytes(bad)
    receipt = store.commit_combined(source, attempt, retrieved_locator=source.locator,
        raw_sha256=sealed.raw_sha256, normalized_sha256=sealed.normalized_sha256,
        custody_artifact_sha256=_sha(bad), derivation=parts.derivation)
    ledger, frozen, kwargs = _judge_context(args, receipt, monkeypatch)
    kwargs["final_attempt_id"] = ledger.reserve(frozen)
    with pytest.raises(ValueError, match="authentication"):
        vault.open_committed_combined_holdout(**kwargs)
    ledger.finish(frozen, kwargs["final_attempt_id"])


def _child_call(child, case):
    return child.acquire_combined_fixture(case["source"],case["normalization"],case["descriptor"],case["proposal"],
        **{key:case[key] for key in ("pinned_source_binding_sha256","pinned_plan_sha256","role_evidence_sha256",
                                    "approved_publisher_host","fixture_bytes")})


def test_combined_fixture_actual_hardened_child_returns_only_dev_and_refuses_scoring(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from harness.model_lab import app_evaluator_process as process
    from test_app_evaluator_process import provision
    root,registry,store,_,_ = provision(tmp_path)
    case = _fixture()
    expected = _expected(case)
    captured = []
    exchange = process._exchange
    def capture(pipe, command, timeout):
        reply = exchange(pipe, command, timeout)
        if command["command"] == "acquire_combined_fixture":
            captured.append(reply)
        return reply
    monkeypatch.setattr(process, "_exchange", capture)
    with process.AppEvaluatorProcess(root/"child",registry,fixture_only=True) as child:
        assert child.boundary["non_dumpable"] and child.boundary["core_dumps_disabled"]
        result = _child_call(child, case)
        assert result.development_csv == expected.development_csv
        assert result.receipt.derivation == expected.derivation
        assert captured == [{"status":"ok","receipt":json.loads(json.dumps(asdict(result.receipt))),
                             "development":process._encode(expected.development_csv)}]
        assert store.verify_combined_receipt(result.receipt) == result.receipt.receipt_sha256
        assert (root/"child"/"source.sealed").read_bytes().startswith(vault._COMBINED_MAGIC)
        assert set(item.name for item in (root/"child").iterdir()) == {"source.sealed","source_receipt.json"}
        assert not hasattr(process.AppEvaluatorWorkerClient, "acquire_combined_fixture")
        with pytest.raises(EvaluatorProcessFailure, match="confirm"):
            child._call({"command":"confirm"})  # v2 receipt cannot enter v1 evaluator
    with process.AppEvaluatorProcess(root/"replacement",registry,fixture_only=True) as replacement:
        with pytest.raises(EvaluatorProcessFailure, match="acquire"):
            _child_call(replacement, case)
    assert not (root/"replacement"/"source.sealed").exists()
    assert store.state_combined(case["source"], **_pins(case)).receipt == result.receipt


def test_combined_fixture_actual_mode_and_repeat_acquire_rejected_before_body(tmp_path):
    pytest.importorskip("cryptography")
    from harness.model_lab import app_evaluator_process as process
    from test_app_evaluator_process import provision
    root,registry,store,_,_ = provision(tmp_path)
    case = _fixture()
    with process.AppEvaluatorProcess(root/"actual",registry,fixture_only=False) as child:
        with pytest.raises(ValueError, match="synthetic"):
            _child_call(child, case)
        with pytest.raises(EvaluatorProcessFailure, match="acquire"):
            child._call({"command":"acquire_combined_fixture"})
    assert store.state_combined(case["source"], **_pins(case)) == CombinedIntakeState("unattempted")
    with process.AppEvaluatorProcess(root/"fixture",registry,fixture_only=True) as child:
        result = _child_call(child, case)
        with pytest.raises(EvaluatorProcessFailure, match="acquire"):
            _child_call(child, case)
    assert store.state_combined(case["source"], **_pins(case)).receipt == result.receipt


def test_combined_fixture_ipc_response_loss_spent_and_never_recovers_dev(tmp_path, monkeypatch):
    pytest.importorskip("cryptography")
    from harness.model_lab import app_evaluator_process as process
    from test_app_evaluator_process import provision
    root,registry,store,_,_ = provision(tmp_path)
    case = _fixture()
    exchange = process._exchange
    def lose(pipe, command, timeout):
        result = exchange(pipe, command, timeout)
        if command["command"] == "acquire_combined_fixture":
            assert store.state_combined(case["source"], **_pins(case)).status == "committed"
            raise EvaluatorProcessFailure("acquire", "evaluator_response_lost")
        return result
    monkeypatch.setattr(process, "_exchange", lose)
    with process.AppEvaluatorProcess(root/"fixture",registry,fixture_only=True) as child:
        with pytest.raises(EvaluatorProcessFailure, match="response_lost"):
            _child_call(child, case)
        assert not child._process.is_alive()
    receipt = store.state_combined(case["source"], **_pins(case)).receipt
    assert store.verify_combined_receipt(receipt) == receipt.receipt_sha256
    monkeypatch.setattr(process, "_exchange", exchange)
    with process.AppEvaluatorProcess(root/"replacement",registry,fixture_only=True) as replacement:
        with pytest.raises(EvaluatorProcessFailure, match="acquire"):
            _child_call(replacement, case)
    assert not (root/"replacement"/"source.sealed").exists()
