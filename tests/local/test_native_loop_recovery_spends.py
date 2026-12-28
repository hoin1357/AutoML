"""Invented-only native numeric recovery. No publisher, external service or real scorer data."""
from contextlib import contextmanager
from threading import Event, Thread
import pytest

from harness import _llm_json
from harness._artifact_io import json_bytes
from harness.recovery_checkpoint_mailbox import service_checkpoint_request
from harness.recovery_epoch_guard import RecoveryEpochBinding, install_new_epoch_exclusions
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.model_lab import app_native_loop_process as proc, declarative_native_loop_registry as reg
from harness.native_loop_controller import ActualBundleLoopController, ActualEquivalenceLoopController
from test_app_evaluator_process import provision
from test_bundle_actual_lifecycle import rows
from test_dot_equivalence_transport import MailboxProbe
from test_studio_native_loop_e2e import _host,single,multi
from harness.recovery_runtime_gate import NativeLoopRecoveryConfig,arm_reviewed_source,reviewed_card_sha256,reviewed_source_intent_sha256,_source_keys
from harness.native_loop_admission_runtime import NativeLoopAdmissionRuntime
from harness.broker.dot_native_loop_transport import DotBundleLoopTransport,DotEquivalenceLoopTransport
from test_recovery_epoch_guard import M


class FakeCAS:
    def __init__(self, journal):
        self.version,self.raw=0,journal.bytes
    def read(self): return self.version,self.raw
    def compare_and_swap(self,v,raw):
        if v!=self.version: raise ValueError('test CAS conflict')
        self.version+=1;self.raw=raw
        return self.version


def boundaries(intake,c,f):
    with intake._transaction(False) as db:
        i=db.execute('SELECT status FROM intakes').fetchall()
    return tuple(tuple(status for status, in states) for states in (i,rows(c),rows(f)))


@contextmanager
def checkpoint_worker(folder,store,args,check,refuse):
    # Independent store is intentionally fake; responder still uses the real
    # write-once operator claim/CAS/reread path. Observe local state BEFORE ACK.
    stop=Event();errors=[];phases=[]
    def serve():
        try:
            while not stop.wait(.01):
                v=store.version
                path=folder/f"checkpoint-{args['binding'].epoch_id}-v{v}.request.json"
                if not path.is_file(): continue
                req=_llm_json.loads(path.read_bytes());phase=req['phase']
                phases.append(phase)
                check(phase,req)
                if phase==refuse:
                    # Simulate no independent readback. Caller must not advance,
                    # publish Search, call prefinal or release a held-out score.
                    return
                service_checkpoint_request(path,store=store,**args)
        except Exception as exc: errors.append(exc)
    thread=Thread(target=serve,daemon=True);thread.start()
    try: yield phases
    finally:
        stop.set();thread.join(4);assert not thread.is_alive()
        if errors: raise errors[0]


def gate_setup(registry,wrapper):
    from harness.recovery_runtime_gate import runtime_build_pins, install_new_registry_marker
    build,deps=runtime_build_pins()
    binding=RecoveryEpochBinding(M.epoch_id,M.sha256,registry.store_id,*[l.store_id for l in registry._ledgers()],build,deps)
    for l in registry._ledgers():
        install_new_epoch_exclusions(l,M,expected_manifest_sha256=M.sha256,binding=binding,expected_binding_sha256=binding.sha256)
    journal=RecoveryCheckpointJournal(M.epoch_id,M.sha256,binding.sha256)
    args=dict(binding=binding,expected_binding_sha256=binding.sha256,manifest=M,expected_store_identity_sha256=journal.store_identity_sha256)
    install_new_registry_marker(registry,binding=binding,expected_binding_sha256=binding.sha256,manifest=M,expected_manifest_sha256=M.sha256)
    config=NativeLoopRecoveryConfig(**args,expected_manifest_sha256=M.sha256,initial_version=0,
            initial_journal_bytes=journal.bytes,expected_initial_checkpoint_sha256=journal.sha256,
            reviewed_cards=(reviewed_card_sha256(wrapper),),timeout_seconds=3)
    return config,FakeCAS(journal),args


@pytest.mark.parametrize('bundle,denied',[(False,None),(True,None),(False,'source'),
    (True,'intake_committed'),(False,'confirmation'),(True,'confirmation_committed'),(False,'final'),
    (False,'child_source_proof'),(True,'child_intake_committed_proof'),(False,'child_final_proof')])
def test_native_recovery_orders_every_external_spend(tmp_path,bundle,denied,monkeypatch):
    source_dir=tmp_path/'invented-cards';source_dir.mkdir(mode=0o700)
    _,_,w,_=_host(source_dir,bundle)
    card=w.base
    root,registry,intake,c,f=provision(tmp_path)
    config,store,args=gate_setup(registry,w)
    pid='7'*32
    private=root/'loop';private.mkdir(mode=0o700)
    runtime=NativeLoopAdmissionRuntime(private,registry,sources=(w,),initialize=True,recovery=config)
    run_dir=private/pid;run_dir.mkdir(mode=0o700)
    boxdir=run_dir/'checkpoint';mail=run_dir/'mailbox'
    gate=config.open_mailbox(boxdir,source=card.source,cancelled=lambda:False)
    tamper=denied is not None and denied.startswith('child_')
    stop_phase=denied[6:-6] if tamper else denied
    if tamper:
        # Simulate a locally lost ACK *after* the trusted owner saw a
        # successful external write. Child must not rely on that owner's bool.
        original=gate.checkpoint
        def disrupted(**kw):
            v=gate.current_version
            got=original(**kw)
            if kw['phase']==stop_phase:
                path=boxdir/f"checkpoint-{gate.binding.epoch_id}-v{v}.response.json"
                path.rename(path.with_suffix('.lost-for-fixture'))
            return got
        monkeypatch.setattr(gate,'checkpoint',disrupted)
    kind='bundle' if bundle else 'equivalence'
    with registry._transaction(True) as db:
        db.execute("INSERT INTO loop16_runs VALUES (?,?,?,?,'planning',0,0,1,0,NULL)",
                   (pid,kind,card.source.binding_sha256,w.expected_planning_sha256))
        db.execute('INSERT INTO loop17_reviewed VALUES (?,?)',(pid,reviewed_card_sha256(w)))
        db.executemany('INSERT INTO loop16_aliases VALUES (?,?)',((k,pid) for k in set(runtime._keys(w))|_source_keys(card.source)))
    T=DotBundleLoopTransport if bundle else DotEquivalenceLoopTransport
    docs=dict(metadata=card.metadata) if bundle else dict(publisher_descriptor=card.publisher_descriptor,descriptor=card.descriptor)
    relay=T(mail,scope=w.planning,expected_planning_sha256=w.expected_planning_sha256,source=card.source,
            accepted_goal=card.accepted_goal,research_mode=card.research_mode,**docs)
    E=proc.ActualBundleLoopEvaluator if bundle else proc.ActualEquivalenceLoopEvaluator
    inputs=dict(member_aliases=card.member_aliases,ignored_members=card.ignored_members) if bundle else dict(normalization=card.normalization)
    kw=dict(registry=registry,authority=relay,approved_publisher_host=card.approved_publisher_host,test_transport=card.fixture_bytes,**inputs)
    with pytest.raises(ValueError): E(state_dir=run_dir/'missing',**kw)
    with pytest.raises(ValueError): E(state_dir=run_dir/'fake',recovery_gate=object(),**kw)
    with pytest.raises(ValueError): E(state_dir=run_dir/'unarmed',recovery_gate=gate,**kw)
    with pytest.raises(ValueError): proc._open_registry(proc.flat._registry_config(registry))
    ev=None
    def author(stage,out):
        req=probe.requests[-1]
        if stage=='decision_1':
            packet=_llm_json.loads(req['messages'][-1][1]); ans={'action':'freeze','candidate_id':packet['history'][0]['candidate_id']}
        else:
            ans=multi._answer(req,True) if bundle else single._answer(req,card)
        out['raw_response']=json_bytes(ans).decode()
    probe=MailboxProbe(mail,{}, {},edit=author)
    for ph in ('join','consultation','ontology','search','decision_1','prefinal'): probe.plans[ph]={}
    states={'source':((),(),()),'intake_committed':(('committed',),(),()),
            'confirmation':(('committed',),(),()),'confirmation_committed':(('committed',),('committed',),()),
            'final':(('committed',),('committed',),())}
    def check(phase,req):
        assert boundaries(intake,c,f)==states[phase]
        if phase=='source':
            assert not probe.requests and req['evidence_sha256']==reviewed_source_intent_sha256(pid,w)
        if phase=='intake_committed':
            # No Search or any data population is part of the public response.
            decode=proc.bundle_source_receipt_from_json if bundle else proc.equivalence_source_receipt_from_json
            r=decode((run_dir/'evaluator'/'source_receipt.json').read_bytes())
            assert req['observed_content_sha256']==sorted(r.content_digests) and req['evidence_sha256']==r.receipt_sha256
            assert ev._release is None and not any(x['native_phase']=='consultation' for x in probe.requests)
        if phase=='confirmation_committed':
            r=proc._parse((run_dir/'evaluator'/'confirmation.json').read_bytes(),bundle=bundle)
            assert req['evidence_sha256']==r.receipt_sha256 and 'confirmation' not in ev._receipts
            assert not any(x['native_phase']=='prefinal' for x in probe.requests)
        if phase in ('confirmation','final'):
            assert probe.requests[-1]['native_phase']==('decision_1' if phase=='confirmation' else 'prefinal')
    ids=dict(project_id=pid,draft_id=pid)
    def run():
        nonlocal ev
        arm_reviewed_source(registry,gate,config=config,wrapper=w,authority=relay,project_id=pid)
        binding=relay.run_planning()
        with registry._transaction(True) as db: db.execute("UPDATE loop16_runs SET stage='acquiring' WHERE id=?",(pid,))
        ev=E(state_dir=run_dir/'evaluator',recovery_gate=gate,**kw)
        rel=ev.acquire(binding=binding)
        ticket=reg.register_native_loop(registry,**ids,receipt=rel.source_receipt,planning_session=relay,
                                        expected_binding_sha256=binding.binding_sha256)
        ev.bind_claim(reg.claim_native_loop(registry,ticket['handle'],**ids,search_sha256=rel.search_view.search_sha256,
                                           approved_scope_sha256=binding.scope.approved_scope_sha256))
        C=ActualBundleLoopController if bundle else ActualEquivalenceLoopController
        return C(relay=relay,evaluator=ev,binding=binding,release=rel,
                 on_stage=lambda value:runtime._stage(pid,value,relay.calls_consumed)).run()
    try:
        with probe:
            with checkpoint_worker(boxdir,store,args|{"fixture_source":card.source},check,None if tamper else denied) as steps:
                if denied:
                    with pytest.raises((ValueError, TimeoutError)): run()
                    assert steps==list(states)[:list(states).index(stop_phase)+1]
                    assert boundaries(intake,c,f)==states[stop_phase]
                    if stop_phase in ('source','intake_committed'): assert ev is None or ev._release is None
                    if stop_phase=='confirmation_committed': assert 'confirmation' not in ev._receipts
                    # A rejected request does not revive a closed evaluator.
                    if ev is not None:
                        with pytest.raises(ValueError): ev.acquire(binding=ev.binding)
                else:
                    result=run()
                    assert steps==list(states) and boundaries(intake,c,f)==(('committed',),)*3
                    journal=RecoveryCheckpointJournal.read(store.raw)
                    assert journal.events[-1].phase=='final' # deliberately *not* completed
                    get=proc.load_committed_bundle_loop_evaluation if bundle else proc.load_committed_equivalence_loop_evaluation
                    snapshot=get(run_dir/'evaluator',registry,project_id=ids['project_id'])
                    assert snapshot['final']==result.final_receipt
                    for phase,i in [('confirmation',2),('final',4)]:
                        m=snapshot[phase]; grant={k:getattr(m,k) for k in proc.flat._GRANT_KEYS}
                        expected=proc.recovery_score_evidence(phase,snapshot['source_receipt'],snapshot['manifest'],
                                                           grant,ev._claim,bundle=bundle)
                        assert journal.events[i].evidence_sha256==expected
                        changed=dict(grant,selection_sha256='0'*64)
                        assert proc.recovery_score_evidence(phase,snapshot['source_receipt'],snapshot['manifest'],
                                                           changed,ev._claim,bundle=bundle)!=expected
    finally:
        if ev is not None: ev.close()
