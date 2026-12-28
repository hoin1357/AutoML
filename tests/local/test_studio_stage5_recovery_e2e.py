"""Stage5 actual app synthetic integration; no real source/LLM/store access.

Each HTTP admission uses an invented host card and new test-owned private
ledgers. Only a scripted response to the app-generated role wire is supplied.
No publisher access, live provider invocation, or official evaluation occurs.
"""
import csv
import io
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import monotonic,sleep

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from harness import studio
from harness._artifact_io import sha256,json_bytes,write_atomic_bytes
from harness.model_lab.declarative_source_intake import NormalizationPlan,normalize_development_csv
from harness.model_lab.declarative_combined_plan import (
    CombinedPublisherDescriptor,CombinedOuterSplitPlan,verify_combined_admission_evidence,
)
from harness.model_lab.declarative_combined_partition import derive_combined_static_partitions
from test_studio_combined_fixture_e2e import (
    _invented_card,_start as _combined_start,_worker as _combined_worker,
    _UNIQUE_ID,GOAL as _COMBINED_GOAL,ORIGIN as _COMBINED_ORIGIN,
)
from test_studio_archive_fixture_e2e import (
    ROOT,ORIGIN,_approved_fixture,_private_host,_count,_assert_no_marker,
    _start,_settle_planning,_research,_records,_csv,_day,_CANARY,_COLUMNS,_SCOPE,
)

pytestmark=pytest.mark.local_contract
_CONFLICT='combined_scope_group_identity_conflict'
_REJECTED_MARKER='INVENTED_REJECTED_PLAN_ONLY'
_BODY_MARKER='INVENTED_PRIVATE_ACQUIRED_BODY_MARKER'


def _combined_host(tmp_path):
    from harness.combined_admission_runtime import CombinedAdmissionRuntime
    from harness.studio_assessment_publication import AssessmentPublication
    runtime_root,prediction_root,registry,intake,conf,final=_private_host(tmp_path)
    base,corrected=_invented_card(group=True)
    desc_doc=base.descriptor.model_dump(mode='json')
    # Reviewed metadata permits alternatives to be named; the invalid first
    # role proposal deliberately binds one documented physical name as both
    # unique row identity AND grouping. Correct documented dependency remains
    # the separate repeated group_code, not a manager-selected default.
    desc_doc['documented_group_keys']=[['row_id'],['group_code']]
    desc=CombinedPublisherDescriptor.model_validate(desc_doc)
    source=replace(base.source,descriptor_sha256=desc.descriptor_sha256)
    planning=replace(base.planning,source_binding_sha256=source.binding_sha256,descriptor_sha256=desc.descriptor_sha256)
    card=replace(base,descriptor=desc,source=source,planning=planning)
    runtime=CombinedAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT,initialize=True)
    publication=AssessmentPublication(registry,runtime.publication_directory,prediction_root)
    app=studio.create_app(tmp_path/'projects',_COMBINED_ORIGIN,'launch-code',root=ROOT,
        assessment_registry=registry,assessment_publication=publication,combined_admission=runtime)
    return app,runtime,registry,intake,conf,final,card,corrected,runtime_root


def _corrected_group_plan(c,admission_id,runtime_root,card,answers,intake):
    mailbox=runtime_root/admission_id/'planning-mailbox';seen=[];deadline=monotonic()+50
    while monotonic()<deadline:
        for path in sorted(mailbox.glob('*/request.json')):
            if path in seen:continue
            ordinal=len(seen)+1
            assert ordinal<=len(answers),'Unexpected fourth/extra prebody role request'
            request=json.loads(path.read_bytes());payload=json.loads(request['messages'][1][1])
            assert request['schema_name']=='CombinedSourceAdmissionProposal' and request['role']=='split_designer'
            assert payload['publisher_descriptor']==card.descriptor.model_dump(mode='json')
            assert payload['accepted_goal']==_COMBINED_GOAL and payload['plan_attempt_ordinal']==ordinal
            assert payload['capabilities']['source_access_authorized'] is False
            assert payload['capabilities']['official_evaluation_authorized'] is False
            # Before every explicit pre-body decision (including correction)
            # neither original source ledger nor body nor a new project exists.
            assert _count(intake,'intakes')==0
            assert not (runtime_root/admission_id/'evaluator').exists()
            _assert_no_marker(request['agent_message'],(_REJECTED_MARKER,'example.invalid',str(_UNIQUE_ID),str(runtime_root)))
            if ordinal==1:assert 'previous_validation_error' not in payload
            else:
                feedback=payload['previous_validation_error']
                assert set(feedback)=={'reason','guidance','approved_scope_unchanged'}
                assert feedback['reason']==_CONFLICT and feedback['approved_scope_unchanged'] is True
            answer=answers[ordinal-1]
            # Initial error is semantic expressibility, not malformed wire.
            # Thus the trusted relay must record a valid schema but decline it.
            assert Draft202012Validator(json.loads(request['schema_json'])).is_valid(answer)
            write_atomic_bytes(path.parent/'response.json',json_bytes({'request_id':request['request_id'],
                'request_sha256':request['request_sha256'],'raw_response':json.dumps(answer,ensure_ascii=False)}))
            seen.append(path)
        response=c.get('/api/combined-admissions/'+admission_id);assert response.status_code==200,response.text
        _assert_no_marker(response.text,(_REJECTED_MARKER,'example.invalid',str(_UNIQUE_ID),str(runtime_root)))
        state=response.json()
        if state['status'] in ('started','failed','deferred','cancelled'):return state,seen
        sleep(.02)
    pytest.fail('Combined corrected plan did not settle')


def test_combined_same_identity_group_rejected_before_body_then_role_corrects_and_app_finishes(tmp_path):
    pytest.importorskip('cryptography')
    app,runtime,registry,intake,conf,final,card,corrected,runtime_root=_combined_host(tmp_path)
    first={**corrected,'plan':{**corrected['plan'],'group_cols':['row_id'],'seed':455,'rationale':_REJECTED_MARKER},
           'reason':'Invented initially inexpressible same-column grouping.'}
    with TestClient(app,base_url=_COMBINED_ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_combined_start(c,card)
        admission,paths=_corrected_group_plan(c,ident,runtime_root,card,[first,corrected],intake)
        assert admission['status']=='started' and len(paths)==2,admission
        assert admission['calls_consumed']==2 and _count(intake,'intakes')==1
        packets=[]
        for i,path in enumerate(paths,1):
            args={name+'_json':(path.parent/(name+'.json')).read_bytes() for name in ('request','response','diagnostic')}
            evidence=verify_combined_admission_evidence(descriptor=card.descriptor,accepted_goal=_COMBINED_GOAL,
                attempt_ordinal=i,previous_validation_error=None if i==1 else _CONFLICT,
                expected_planning_authority_sha256=card.planning.planning_authority_sha256,
                expected_model=card.planning.model,expected_effort=card.planning.effort,**args)
            assert evidence.proposal.model_dump(mode='json')==[first,corrected][i-1]
            assert evidence.receipt['provider_verified'] is False
            assert evidence.receipt['source_access_authorized'] is False
            assert evidence.receipt['official_access_authorized'] is False
            for name,raw in args.items():assert evidence.receipt[name.removesuffix('_json')+'_file_sha256']==sha256(raw)
            packets.append(evidence)
        assert packets[0].role_evidence_sha256!=packets[1].role_evidence_sha256
        project_id=admission['project_id'];path='/api/projects/'+project_id;project=tmp_path/'projects'/project_id
        authority=registry.claimed_for_publication(project_id).authority;receipt=authority.receipt
        assert authority.admission_calls==2 and authority.max_calls==card.planning.max_calls-2
        assert 0<authority.max_seconds<card.planning.max_seconds
        assert authority.scope_lock.plan.model_dump(mode='json')==corrected['plan']
        assert receipt.derivation.plan_sha256==packets[1].receipt['plan_sha256']
        assert receipt.derivation.role_evidence_sha256==packets[1].role_evidence_sha256
        assert intake.verify_combined_receipt(receipt)==receipt.receipt_sha256
        norm=normalize_development_csv(card.fixture_bytes,card.normalization)
        expected=derive_combined_static_partitions(norm,CombinedOuterSplitPlan.model_validate(corrected['plan']),
            expected_source_sha256=sha256(norm),expected_plan_sha256=receipt.derivation.plan_sha256,
            source_binding_sha256=card.source.binding_sha256,role_evidence_sha256=receipt.derivation.role_evidence_sha256)
        assert expected.derivation==receipt.derivation and (project/'input.csv').read_bytes()==expected.development_csv
        held=tuple(r['row_id'] for r in csv.DictReader(io.StringIO(expected.holdout_csv.decode())))
        assert held and all(value.encode() not in expected.development_csv for value in held)
        dev_groups={r['group_code'] for r in csv.DictReader(io.StringIO(expected.development_csv.decode()))}
        held_groups={r['group_code'] for r in csv.DictReader(io.StringIO(expected.holdout_csv.decode()))}
        assert dev_groups and held_groups and not dev_groups&held_groups
        view,history,answered=_combined_worker(c,path,project,group=True,held_ids=held)
        assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False,view
        assert view['assessment_result']['passed'] and 'DeclarativeFreezeChoice' in history and 'DeclarativeFinalChoice' in history
        assert answered==[1,2] and _count(conf)==_count(final)==1
        for ledger in (conf,final):
            with ledger._transaction(False) as db:assert db.execute("SELECT COUNT(*) FROM attempts WHERE status='committed'").fetchone()[0]==1
        report=c.get(path+'/files/report');assert report.status_code==200
        result=c.post(path+'/predict',files={'file':('target-free.csv',b'x\n260\n261\n','text/csv')})
        assert result.status_code==200 and result.json()['rows']==2
        assert c.get(path+'/files/'+result.json()['id']).status_code==200
        assert c.post(route,json=body).status_code==409
        assert c.post(path+'/resume',json={}).status_code==409 and c.post(path+'/retry',json={}).status_code==409
        for artifact in project.rglob('*'):
            if artifact.is_file():_assert_no_marker(artifact.read_bytes(),held+(_REJECTED_MARKER,))


def _archive_body(mode,raw):
    if mode=='header':return raw.replace(b'observed_date',_BODY_MARKER.encode(),1)
    if mode=='encoding':return b'\xff\xfe'+_BODY_MARKER.encode()+b'\xff'
    if mode=='shape':return b'\n'.join(raw.splitlines()[:-1])+b'\n'
    if mode=='date':return _csv(_records('invalid-date'))
    if mode=='coverage':return _csv(_records('outside-coverage'))
    if mode=='identity':return _csv(_records('duplicate-grain'))
    rows=_records()
    if mode=='partition-shape':
        rows[3]['marker']=_BODY_MARKER+'\x00'
        return _csv(rows)
    if mode=='partition-capacity':
        # No records in declared later interval; move the invented original
        # final rows into distinct earlier grain keys, keeping exact shape.
        for row in rows:
            if row['observed_date']>=_day(100):
                day_number=(date.fromisoformat(row['observed_date'])-date.fromisoformat(_day(0))).days
                row['observed_date']=_day(day_number-10)
                row['hour']=str(int(row['hour'])+1)
        return _csv(rows)
    if mode=='search-numeric':
        rows[3]['x']=_BODY_MARKER
        return _csv(rows)
    return raw


def _archive_host(tmp_path,mode,*,alias=None):
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    from harness.studio_archive_publication import ArchivePublication
    runtime_root,prediction_root,registry,intake,confirmation,final=_private_host(tmp_path)
    card,proposal=_approved_fixture()
    card=replace(card,fixture_bytes=_archive_body(mode,card.fixture_bytes))
    if alias is not None:card=alias(card)
    runtime=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),initialize=True,root=ROOT)
    publication=ArchivePublication(registry,runtime.publication_directory,prediction_root)
    app=studio.create_app(tmp_path/'projects',ORIGIN,'launch-code',root=ROOT,assessment_registry=registry,
        archive_admission=runtime,archive_publication=publication)
    return app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root


@pytest.mark.parametrize('mode,reason,ledger_status',[
    ('header','archive_acquire_normalization_header','closed_without_receipt'),
    ('encoding','archive_acquire_normalization_encoding','closed_without_receipt'),
    ('shape','archive_acquire_normalization_shape','closed_without_receipt'),
    ('date','archive_acquire_date_format_invalid','closed_without_receipt'),
    ('coverage','archive_acquire_date_coverage_invalid','closed_without_receipt'),
    ('identity','archive_acquire_identity_invalid','closed_without_receipt'),
    ('partition-shape','archive_acquire_partition_shape','closed_without_receipt'),
    ('partition-capacity','archive_acquire_partition_invalid','closed_without_receipt'),
    ('search-numeric','archive_acquire_search_numeric_invalid','closed_without_receipt'),
    ('metadata-unattempted','archive_acquire_metadata_rejected','unattempted'),
])
def test_archive_real_fixture_child_acquisition_failures_public_fixed_codes_no_retry(tmp_path,monkeypatch,mode,reason,ledger_status):
    if mode=='metadata-unattempted':
        # Test-only transport tamper on the metadata commitment. The genuine
        # spawned child must reject before requesting the invented body.
        from harness.model_lab.app_archive_evaluator_process import ArchiveAppEvaluatorProcess
        original=ArchiveAppEvaluatorProcess.acquire_fixture
        def wrong_pin(self,**kwargs):
            return original(self,**{**kwargs,'expected_role_evidence_sha256':'0'*64})
        monkeypatch.setattr(ArchiveAppEvaluatorProcess,'acquire_fixture',wrong_pin)
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root=_archive_host(tmp_path,mode)
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        assert len(seen)==1 and admission['status']=='failed' and not admission.get('project_id'),admission
        assert admission['reason']==reason and admission['reason_message'],admission
        failure=admission['acquisition_failure']
        assert failure['stage']=='acquire' and failure['error_code']==reason and failure['ledger_status']==ledger_status
        assert type(failure['failure_receipt_recorded']) is bool and failure['retry_permitted'] is False
        _assert_no_marker(json.dumps(admission),(_CANARY,_BODY_MARKER,str(runtime_root),'example.invalid'))
        assert _count(confirmation)==_count(final)==0
        if ledger_status=='closed_without_receipt':
            assert _count(intake,'intakes')==1
            with intake._transaction(False) as db:
                assert db.execute("SELECT COUNT(*) FROM intakes WHERE status='closed_without_receipt'").fetchone()[0]==1
        else:assert _count(intake,'intakes')==0
        assert not any((tmp_path/'projects').rglob('request.json'))
        assert not any((tmp_path/'projects').rglob('input.csv'))
        assert c.post(route,json=body).status_code==409
    from harness.archive_admission_runtime import ArchiveAdmissionRuntime
    reopened=ArchiveAdmissionRuntime(runtime_root,registry,sources=(card,),root=ROOT)
    assert reopened.cards()[0]['available'] is False
    # Failure reason projection survives journal reopen, still no second plan.
    reopened_status=reopened.status(ident)
    assert reopened_status['reason']==reason and reopened_status['acquisition_failure']==failure


def test_old_combined_first_role_and_evidence_exact_wire_bytes_unchanged():
    from test_declarative_combined_evidence import _relay_packet
    packet=_relay_packet()
    # Captured deterministically from exact prior code-only Stage4 checkout
    # with no store or source access. Do not compare or restamp real receipts.
    assert sha256(packet['request_json'])=='d59b1e6a0edd27dcebdde16868674d8e40a53a93e875431c18b28bf6b47206ec'
    assert sha256(packet['response_json'])=='5a03ac01c4ca5f61ab69a24d0eca0676b5e1c274d0fb4bc89e52df08d16d73c3'
    assert sha256(packet['diagnostic_json'])=='1ffa1c92d2de0b71597e098188ce1fddb6fad582cace24e221207860084fd089'
    evidence=verify_combined_admission_evidence(**packet)
    assert evidence.role_evidence_sha256==sha256(json_bytes(evidence.receipt))=='ec05953b77c4ba598d0b263bd2d1ccc0afc4a29a8cc8b5772806e3c241c0db31'


_PHYSICAL_HEADER=('Measured calendar date','Recorded hour','Observation marker','Feature X','Feature Z','Derived outcome','Recorded outcome')


def _alias_card(card,*,wrong=False):
    # Explicitly approved one complete ordered physical header. Not an
    # application patch to infer or repair unknown source names.
    plan=NormalizationPlan('csv_header_aliases',_COLUMNS,expected_rows=220,header_aliases=(_PHYSICAL_HEADER,))
    header=list(_PHYSICAL_HEADER)
    if wrong:header[3]=_BODY_MARKER # wrong literal, same row shape, no fallback
    out=io.StringIO(newline='');writer=csv.writer(out,lineterminator='\n');writer.writerow(header)
    writer.writerows([r[name] for name in _COLUMNS] for r in _records())
    source=replace(card.source,normalization_sha256=plan.digest)
    planning=replace(card.planning,source_binding_sha256=source.binding_sha256)
    return replace(card,source=source,planning=planning,normalization=plan,fixture_bytes=out.getvalue().encode())


@pytest.mark.parametrize('wrong',[False,True])
def test_archive_explicit_complete_header_alias_body_and_actual_prediction(tmp_path,wrong):
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root=_archive_host(tmp_path,'valid',alias=lambda card:_alias_card(card,wrong=wrong))
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        assert len(seen)==1 and _count(intake,'intakes')==1
        if wrong:
            assert admission['status']=='failed' and admission['reason']=='archive_acquire_normalization_header',admission
            assert admission['acquisition_failure']['ledger_status']=='closed_without_receipt'
            assert _count(confirmation)==_count(final)==0 and not admission.get('project_id')
            _assert_no_marker(json.dumps(admission),(_BODY_MARKER,_CANARY,*_PHYSICAL_HEADER))
            assert c.post(route,json=body).status_code==409
            return
        assert admission['status']=='started',admission
        from harness.model_lab.declarative_archive_contracts import archive_claimed_for_publication
        project_id=admission['project_id'];project=tmp_path/'projects'/project_id;path='/api/projects/'+project_id
        authority=archive_claimed_for_publication(registry,project_id).authority;receipt=authority.receipt
        assert receipt.raw_sha256==sha256(card.fixture_bytes)
        # Byte exact canonical header, unchanged source value bytes (all
        # invented records); raw and normalized identities are distinct.
        normalized=_csv(_records())
        assert normalize_development_csv(card.fixture_bytes,card.normalization)==normalized
        assert receipt.normalized_sha256==sha256(normalized)!=receipt.raw_sha256
        assert receipt.source.normalization_sha256==card.normalization.digest
        assert receipt.partition_receipt.full_source.csv_sha256==sha256(normalized)
        assert intake.verify_combined_receipt(receipt.intake_receipt)==receipt.underlying_receipt_sha256
        assert not (project/'input.csv').exists()
        view,history=_research(c,path,project,runtime_root)
        assert view['assessment_verified'] and view['fixture_only'] and view['official_evaluation'] is False,view
        assert view['claim_scope']==_SCOPE and view['assessment_result']['passed']
        assert 'ArchiveFinalChoice' in history and _count(confirmation)==_count(final)==1
        assert c.get(path+'/files/report').status_code==200
        template=c.get(path+'/files/template');assert template.status_code==200
        assert next(csv.reader(io.StringIO(template.content.decode('utf-8-sig'))))==['x']
        got=c.post(path+'/predict',files={'file':('no-target.csv',b'x\n240\n241\n','text/csv')})
        assert got.status_code==200 and got.json()['rows']==2
        assert c.get(path+'/files/'+got.json()['id']).status_code==200
        for file in (project/'dot-archive-research-mailbox').glob('*/request.json'):
            _assert_no_marker(file.read_bytes(),_PHYSICAL_HEADER+(_CANARY,))
        assert c.post(route,json=body).status_code==409
        assert c.post(path+'/resume',json={}).status_code==409 and c.post(path+'/retry',json={}).status_code==409


def test_archive_explicit_named_baseline_insufficient_calls_stops_before_any_intake(tmp_path):
    # One planning call leaves six, but the registered named comparator must
    # itself be measured. App may not silently drop it or fetch then replan.
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root=_archive_host(tmp_path,'valid',
        alias=lambda card:replace(card,planning=replace(card.planning,max_calls=7)))
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c)
        admission,seen=_settle_planning(c,ident,runtime_root,card.descriptor,[proposal],intake=intake)
        assert len(seen)==1 and admission['status']=='failed' and admission['reason']=='research_budget_exhausted',admission
        assert 'acquisition_failure' not in admission and _count(intake,'intakes')==_count(confirmation)==_count(final)==0
        assert c.post(route,json=body).status_code==409


def test_archive_documented_one_per_day_impossible_short_window_rejected_before_body(tmp_path):
    from harness.model_lab.declarative_archive_plan import ArchivePublisherDescriptor
    def one_per_day(card):
        doc=card.descriptor.model_dump(mode='json')
        doc['documented_row_grain']={'kind':'one_observation_per_date','description':'Invented documented single observation per calendar day.'}
        doc['documented_grain_keys']=[['observed_date']]
        doc['observation_description']='Invented exactly one recorded observation per day.'
        descriptor=ArchivePublisherDescriptor.model_validate(doc)
        normalization=NormalizationPlan('csv_header',_COLUMNS,expected_rows=110)
        source=replace(card.source,descriptor_sha256=descriptor.descriptor_sha256,normalization_sha256=normalization.digest)
        planning=replace(card.planning,source_binding_sha256=source.binding_sha256,descriptor_sha256=descriptor.descriptor_sha256)
        return replace(card,descriptor=descriptor,normalization=normalization,source=source,planning=planning,
            fixture_bytes=_csv([row for row in _records() if row['hour']=='0']))
    app,runtime,registry,intake,confirmation,final,card,proposal,runtime_root=_archive_host(tmp_path,'valid',alias=one_per_day)
    invalid={**proposal,'plan':{**proposal['plan'],'grain_columns':['observed_date'],
        'search_windows':[{**proposal['plan']['search_windows'][0],'train_cutoff':_day(10)},proposal['plan']['search_windows'][1]]}}
    deferred={'action':'defer','plan':None,'reason':'Invented insufficient registered calendar window.'}
    with TestClient(app,base_url=ORIGIN,headers={'X-Studio':'1'}) as c:
        ident,route,body=_start(c)
        admission,paths=_settle_planning(c,ident,runtime_root,card.descriptor,[invalid,deferred],intake=intake)
        assert admission['status']=='deferred' and len(paths)==2,admission
        retry=next(json.loads(p.read_bytes()) for p in paths if json.loads(json.loads(p.read_bytes())['messages'][1][1])['plan_attempt_ordinal']==2)
        payload=json.loads(retry['messages'][1][1]);assert payload['previous_validation_error']['reason']=='archive_window_capacity_impossible'
        assert _count(intake,'intakes')==_count(confirmation)==_count(final)==0
        assert c.post(route,json=body).status_code==409
