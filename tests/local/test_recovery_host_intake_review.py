"""Synthetic app-owned source/intake review; no live source or connector."""
from dataclasses import replace
import json
from time import monotonic,sleep

import pytest

from harness._artifact_io import json_bytes,write_atomic_bytes
from harness.recovery_host_intake_review import read_native_host_intake_review
from harness.recovery_runtime_gate import reviewed_source_intent_sha256
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from test_studio_recovery_checkpoint_e2e import _recovery_host,_client,_start,_counts,_await_checkpoint,_service
import test_studio_bundle_native_e2e as multi
import test_studio_equivalence_native_e2e as single


@pytest.mark.parametrize("bundle",[False,True])
def test_review_native_intake_without_request_or_claim(tmp_path,bundle):
    rt,registry,card,app,cfg,fake=_recovery_host(tmp_path,bundle,timeout=25)
    with _client(app(rt)) as c:
        pid,_,_=_start(c,card)
        path,state=_await_checkpoint(c,rt,pid,"source")
        root=rt.private_root/pid
        assert state["checkpoint_waiting_phase"]=="source"
        assert _counts(registry)==[0,0,0]
        checked=[]
        def review(phase,**extra):
            version,raw=fake.read()
            args=dict(project_dir=root,registry=registry,project_id=pid,wrapper=card,phase=phase,
                      binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,
                      manifest=cfg.manifest,expected_store_identity_sha256=cfg.expected_store_identity_sha256,
                      current_version=version,current_journal=RecoveryCheckpointJournal.read(raw))
            return read_native_host_intake_review(**(args|extra))
        source=review("source")
        assert source.evidence_sha256==reviewed_source_intent_sha256(pid,card)
        assert source.source_binding_sha256==card.base.source.binding_sha256 and source.observed_content_sha256==()
        # The expected proof derives from trusted app state; it is not the
        # requested evidence. A different proposed transition is refused.
        event=fake.journal.next(manifest=cfg.manifest,source=card.base.source,
                                phase="source",evidence_sha256="f"*64).events[-1]
        with pytest.raises(ValueError):source.verify(event)
        with pytest.raises(ValueError):review("intake_committed")
        with pytest.raises(ValueError):review("source",expected_binding_sha256="0"*64)
        with pytest.raises(ValueError):review("source",project_id="0"*32)
        # Consume this independently verified invented source intent. The
        # real operator uses native connector CAS; this is the synthetic fixture.
        _service(path,cfg,fake,source=card.base.source)
        checked.append("source")
        seen=set()
        deadline=monotonic()+20
        while monotonic()<deadline:
            for f in (root/"mailbox").glob("*/request.json"):
                if f in seen: continue
                req=json.loads(f.read_bytes())
                ph=req["native_phase"]
                assert ph in (("join","outer","inner") if bundle else ("outer","inner"))
                answer=multi._answer(req,True) if bundle else single._answer(req,card.base)
                write_atomic_bytes(f.with_name("response.json"),json_bytes(dict(request_id=req["request_id"],
                                    request_sha256=req["request_sha256"],raw_response=json.dumps(answer))))
                seen.add(f)
            status=c.get("/api/native-loop-admissions/"+pid).json()
            if status["checkpoint_waiting_phase"]=="intake_committed":break
            assert status["stage"] in ("planning","acquiring")
            sleep(.03)
        intake_path,status=_await_checkpoint(c,rt,pid,"intake_committed")
        assert _counts(registry)==[1,0,0]
        assert not (root/"evaluator"/"admission_claim.json").exists()
        intake=review("intake_committed")
        doc=json.loads(intake_path.read_bytes())
        assert intake.phase=="intake_committed" and intake.evidence_sha256==doc["evidence_sha256"]
        assert list(intake.observed_content_sha256)==doc["observed_content_sha256"]
        assert not (root/"evaluator"/"artifact.json").exists()
        # Original planning mailbox and committed receipt are independent
        # evidence; corrupt either without changing the proposal and reject.
        plan_file=next((root/"mailbox").glob("*/response.json"))
        old=plan_file.read_bytes()
        try:
            plan_file.write_bytes(b'{}')
            with pytest.raises(ValueError):review("intake_committed")
        finally:plan_file.write_bytes(old)
        r=root/"evaluator"/"source_receipt.json"
        old=r.read_bytes()
        try:
            receipt=json.loads(old)
            receipt["raw_sha256"]="d"*64
            r.write_bytes(json_bytes(receipt))
            with pytest.raises(ValueError):review("intake_committed")
        finally:r.write_bytes(old)
        assert review("intake_committed")==intake
        # Stale phase/head, or an unapproved proposed hash, cannot be reviewed.
        with pytest.raises(ValueError):review("source")
        with pytest.raises(ValueError):review("intake_committed",current_journal=cfg.journal)
        modified=replace(fake.journal.next(manifest=cfg.manifest,source=card.base.source,
                         phase="intake_committed",evidence_sha256=intake.evidence_sha256,
                         observed_content_sha256=intake.observed_content_sha256).events[-1],evidence_sha256="f"*64)
        with pytest.raises(ValueError):intake.verify(modified)
        # Cancellation before ACK leaves this synthetic intake already
        # committed but never releases Search or reserves any score.
        assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success
        with pytest.raises(ValueError):review("intake_committed")
        assert _counts(registry)==[1,0,0] and fake.journal.events[-1].phase=="source"
