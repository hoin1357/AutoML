"""Invented app-only pre-score producer/readback checks; no real data or service."""
from dataclasses import replace
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.model_lab import app_native_loop_process as proc
from harness.recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_score_attestation import ScoreAttestation,verify_score_attestation

import test_native_loop_recovery_spends as fixture


def _capture(monkeypatch):
    original=fixture.gate_setup
    captured={}
    def setup(registry,wrapper):
        config,store,args=original(registry,wrapper)
        captured.update(registry=registry,source=wrapper.base.source,store=store)
        return config,store,args
    monkeypatch.setattr(fixture,"gate_setup",setup)
    return captured


@pytest.mark.parametrize("bundle",[False,True])
def test_parent_score_metadata_is_independently_reconstructed_before_spend(tmp_path,monkeypatch,bundle):
    captured=_capture(monkeypatch)
    original=fixture.checkpoint_worker
    checked=[]
    def worker(folder,store,args,check,refuse):
        def inspect(phase,request):
            check(phase,request)
            if phase not in ("confirmation","final"): return
            current=RecoveryCheckpointJournal.read(store.raw)
            source=captured["source"]
            review_args=dict(project_id=folder.parent.name,bundle=bundle,source=source,phase=phase,
                binding=args["binding"],expected_binding_sha256=args["expected_binding_sha256"],
                expected_store_identity_sha256=args["expected_store_identity_sha256"],
                current_version=store.version,current_journal=current)
            def derive():
                return proc.read_native_loop_score_review(folder.parent,captured["registry"],**review_args)
            expected=derive()
            assert verify_score_attestation(folder,expected=expected,current_version=store.version,
                                            current_journal=current)==expected
            assert expected.evidence_sha256==request["evidence_sha256"]
            assert expected.grant.phase==phase and expected.scope.source_binding_sha256==source.binding_sha256
            root=folder.parent/"evaluator"
            if phase=="confirmation":
                # This is before the evaluator child receives its artifact or
                # consumes a scoring row. Only metadata is materialized.
                assert not (root/"artifact.json").exists() and not (root/"confirmation.json").exists()
            else:
                assert (root/"confirmation.json").is_file() and not (root/"final.json").exists()
            path=root/("score-"+phase+".review.json")
            original_bytes=path.read_bytes()
            review=_llm_json.loads(original_bytes)
            assert set(review)=={"schema","phase","manifest","grant"}
            assert not set(review["manifest"]).intersection({
                "model","candidate","baseline","transform_state","classes","measure_choice",
                "original_header","tuple_types","scores","model_score","baseline_score","rows"})
            # The independent reader reconstructs the actual selected decision,
            # not a grant copied from the checkpoint request or its sidecar.
            try:
                review["grant"]["grant_sha256"]="0"*64
                path.write_bytes(json_bytes(review))
                with pytest.raises(ValueError,match="native_loop_score_review_unverified"):
                    derive()
            finally:
                path.write_bytes(original_bytes)
            assert derive()==expected
            checked.append(phase)
        return original(folder,store,args,inspect,refuse)
    monkeypatch.setattr(fixture,"checkpoint_worker",worker)
    fixture.test_native_recovery_orders_every_external_spend(tmp_path,bundle,None,monkeypatch)
    assert checked==["confirmation","final"]


@pytest.mark.parametrize("phase,mutation",[("confirmation","roles"),("final","review")])
def test_child_rebind_rejects_matching_ack_with_mutated_app_evidence(tmp_path,monkeypatch,phase,mutation):
    captured=_capture(monkeypatch)
    original=RecoveryCheckpointMailbox.checkpoint
    damaged=[]
    def checkpoint(self, **kw):
        version=self.current_version
        result=original(self, **kw)
        if kw["phase"]==phase:
            # Exact durable ACK remains intact. Alter independent metadata AFTER
            # parent accepted it; the child must bind its actual artifact/roles.
            ack=self._directory/f"checkpoint-{self.binding.epoch_id}-v{version}.response.json"
            assert ack.is_file()
            if mutation=="roles":
                path=self._directory/f"score-{self.binding.epoch_id}-v{version}-{phase}.attestation.json"
                att=ScoreAttestation.read(path.read_bytes())
                stage,_=att.ordered_roles[-1]
                changed=replace(att,ordered_roles=att.ordered_roles[:-1]+((stage,"0"*64),))
                # Old spend hash alone cannot distinguish this substitution.
                assert changed.evidence_sha256==att.evidence_sha256
                path.write_bytes(changed.bytes)
            else:
                path=self._directory.parent/"evaluator"/("score-"+phase+".review.json")
                review=_llm_json.loads(path.read_bytes())
                review["manifest"]["candidate_sha256"]="0"*64
                path.write_bytes(json_bytes(review))
            damaged.append(phase)
        return result
    monkeypatch.setattr(RecoveryCheckpointMailbox,"checkpoint",checkpoint)
    with pytest.raises(ValueError,match="equivalence_actual_"+phase+"_failed"):
        fixture.test_native_recovery_orders_every_external_spend(tmp_path,False,None,monkeypatch)
    assert damaged==[phase]
    registry=captured["registry"]
    expected=(("committed",),(),()) if phase=="confirmation" else (("committed",),("committed",),())
    assert fixture.boundaries(*registry._ledgers())==expected
    # Durable independent spend may remain consumed; no child retry or local
    # reservation was performed and no successful run is reported.
    journal=RecoveryCheckpointJournal.read(captured["store"].raw)
    assert journal.events[-1].phase==phase
