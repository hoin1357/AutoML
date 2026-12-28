"""Synthetic original-app role-terminal closure tests; no live data/connector."""
from dataclasses import replace
import json
from time import monotonic,sleep

import pytest

from harness._artifact_io import json_bytes,write_atomic_bytes
from harness.recovery_host_closed_review import NativeHostClosedReviewContext
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_runtime_gate import reviewed_source_intent_sha256

import test_studio_recovery_checkpoint_e2e as fixture


def _review(context,cfg,fake,**extra):
    version,raw=fake.read()
    kw=dict(current_version=version,current_journal=RecoveryCheckpointJournal.read(raw),
            binding=cfg.binding,expected_binding_sha256=cfg.expected_binding_sha256,manifest=cfg.manifest)
    return context.review(**(kw|extra))


def _check(context,cfg,fake,path,*,observed):
    reviewed=_review(context,cfg,fake)
    request=json.loads(path.read_bytes())
    assert reviewed.phase=="closed" and reviewed.evidence_sha256==request["evidence_sha256"]
    assert reviewed.observed_content_sha256==tuple(observed)
    assert request["observed_content_sha256"]==list(observed)
    # The proposal does not authorize an altered close. The independent
    # review is derived from unchanged original app role/ledger facts.
    proposed=fake.journal.next(manifest=cfg.manifest,source=context.source,phase="closed",
                           evidence_sha256="f"*64,observed_content_sha256=tuple(observed)).events[-1]
    with pytest.raises(ValueError):reviewed.verify(proposed)
    # Original role evidence cannot be swapped while the request is parked.
    responses=list((context.project_directory/"mailbox").glob("*/response.json"))
    evidence=responses[-1]; raw=evidence.read_bytes()
    try:
        evidence.write_bytes(b"{}")
        with pytest.raises(ValueError):_review(context,cfg,fake)
    finally:evidence.write_bytes(raw)
    assert _review(context,cfg,fake)==reviewed
    with pytest.raises(ValueError):_review(context,cfg,fake,current_journal=cfg.journal)
    return reviewed


@pytest.mark.parametrize("bundle",[False,True])
def test_explicit_prebody_defer_closes_only_original_source_intent(tmp_path,bundle):
    rt,registry,card,app,cfg,fake=fixture._recovery_host(tmp_path,bundle,timeout=30)
    with fixture._client(app(rt)) as c:
        pid,_,_=fixture._start(c,card)
        root=rt.private_root/pid
        context=NativeHostClosedReviewContext(rt,pid,card)
        path,_=fixture._await_checkpoint(c,rt,pid,"source")
        with pytest.raises(ValueError):_review(context,cfg,fake)
        fixture._service(path,cfg,fake,source=card.base.source)
        deadline=monotonic()+15
        reqfile=None
        while monotonic()<deadline:
            matches=list((root/"mailbox").glob("*/request.json"))
            if matches:
                reqfile,=matches;break
            sleep(.025)
        assert reqfile is not None
        req=json.loads(reqfile.read_bytes())
        assert req["native_phase"]==("join" if bundle else "outer")
        answer=dict(action="defer",plan=None,reason="Invented explicit documentary defer.")
        write_atomic_bytes(reqfile.with_name("response.json"),json_bytes(dict(request_id=req["request_id"],
                          request_sha256=req["request_sha256"],raw_response=json.dumps(answer))))
        close,status=fixture._await_checkpoint(c,rt,pid,"closed")
        assert status["checkpoint_waiting_phase"]=="closed" and status["stage"]=="planning"
        assert fixture._counts(registry)==[0,0,0] and not (root/"evaluator").exists()
        assert fake.journal.events[-1].evidence_sha256==reviewed_source_intent_sha256(pid,card)
        reviewed=_check(context,cfg,fake,close,observed=())
        fixture._service(close,cfg,fake,source=card.base.source)
        assert fake.journal.events[-1].evidence_sha256==reviewed.evidence_sha256
        assert fake.journal.events[-1].phase=="closed" and fixture._counts(registry)==[0,0,0]
        with pytest.raises(ValueError):_review(context,cfg,fake)


@pytest.mark.parametrize("bundle,terminal",[(False,"report"),(True,"postreport")])
def test_explicit_report_closes_exact_committed_intake_and_no_final(tmp_path,monkeypatch,bundle,terminal):
    rt,registry,card,app,cfg,fake=fixture._recovery_host(tmp_path,bundle,timeout=35)
    with fixture._client(app(rt)) as c:
        pid,_,_=fixture._start(c,card)
        context=NativeHostClosedReviewContext(rt,pid,card)
        original=fixture._service; checked=[]
        def service(reqfile,cfg_,fake_,*,source):
            if json.loads(reqfile.read_bytes())["phase"]=="closed":
                prior=fake_.journal
                assert prior.events[-1].phase==("intake_committed" if terminal=="report" else "confirmation_committed")
                assert fixture._counts(registry)==[1,int(terminal=="postreport"),0]
                observed=prior.events[1].observed_content_sha256
                assert observed
                reviewed=_check(context,cfg_,fake_,reqfile,observed=observed)
                checked.append(reviewed)
            return original(reqfile,cfg_,fake_,source=source)
        monkeypatch.setattr(fixture,"_service",service)
        fixture._drive(c,rt,registry,card,pid,cfg,fake,bundle=bundle,terminal=terminal)
        assert len(checked)==1
        last=fake.journal.events[-1]
        assert last.phase=="closed" and last.evidence_sha256==checked[0].evidence_sha256
        assert last.observed_content_sha256==fake.journal.events[1].observed_content_sha256
        assert fixture._counts(registry)==[1,int(terminal=="postreport"),0]
        with pytest.raises(ValueError):_review(context,cfg,fake)


@pytest.mark.parametrize("uncertain_score",[False,True])
def test_postintake_explicit_consultation_defer_or_uncertain_score_denial(tmp_path,uncertain_score):
    from harness.evaluator_reservation import FrozenEvaluation
    from harness._artifact_io import sha256
    import test_studio_equivalence_native_e2e as single
    rt,registry,card,app,cfg,fake=fixture._recovery_host(tmp_path,False,timeout=30)
    with fixture._client(app(rt)) as c:
        pid,_,_=fixture._start(c,card)
        context=NativeHostClosedReviewContext(rt,pid,card)
        root=rt.private_root/pid
        source_path,_=fixture._await_checkpoint(c,rt,pid,"source")
        fixture._service(source_path,cfg,fake,source=card.base.source)
        seen=set();intake_done=False;terminal_sent=False
        deadline=monotonic()+20
        while monotonic()<deadline:
            for reqpath in (root/"mailbox").glob("*/request.json"):
                if reqpath in seen:continue
                req=json.loads(reqpath.read_bytes());ph=req["native_phase"]
                if ph=="consultation":
                    assert intake_done
                    answer=dict(action="defer",scope=None,reason="Invented explicit consultation defer.")
                    terminal_sent=True
                else:
                    assert ph in ("outer","inner")
                    answer=single._answer(req,card.base)
                seen.add(reqpath)
                write_atomic_bytes(reqpath.with_name("response.json"),json_bytes(dict(request_id=req["request_id"],
                                   request_sha256=req["request_sha256"],raw_response=json.dumps(answer))))
            if not intake_done:
                matches=[f for f in (root/"checkpoint").glob("*.request.json")
                         if json.loads(f.read_bytes())["phase"]=="intake_committed"]
                if matches:
                    p,=matches
                    fixture._service(p,cfg,fake,source=card.base.source)
                    intake_done=True
            if terminal_sent:break
            sleep(.025)
        assert intake_done and terminal_sent
        close,status=fixture._await_checkpoint(c,rt,pid,"closed")
        assert status["stage"]=="consultation" and fixture._counts(registry)==[1,0,0]
        observed=fake.journal.events[-1].observed_content_sha256
        if not uncertain_score:
            reviewed=_check(context,cfg,fake,close,observed=observed)
            fixture._service(close,cfg,fake,source=card.base.source)
            assert fake.journal.events[-1].evidence_sha256==reviewed.evidence_sha256
            assert fake.journal.events[-1].observed_content_sha256==observed
        else:
            # A test-only unknown reservation appears after the original app
            # proposed closure. No held data read, no score, no release.
            source=card.base.source
            pins=[sha256(("synthetic-uncertain-"+str(i)).encode()) for i in range(5)]
            registry._confirmation.reserve(FrozenEvaluation(source.family,source.edition,source.aliases,*pins))
            before=fake.read()
            with pytest.raises(ValueError):_review(context,cfg,fake)
            assert fake.read()==before and fake.journal.events[-1].phase=="intake_committed"
            assert c.post("/api/native-loop-admissions/"+pid+"/cancel").is_success
            assert fixture._counts(registry)==[1,1,0]
