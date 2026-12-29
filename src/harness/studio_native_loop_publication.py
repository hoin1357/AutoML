"""v2-native publication; no source opening, fitting, scoring or winner selection.

Verified terminal decisions are separate: a committed Final opens frozen
prediction; a DEV-only report shows Search experiments but no model access.
"""
from html import escape
import json
import math
import os
import re
import sqlite3
from time import time
from uuid import uuid4

from ._artifact_io import ArtifactIntegrityError, json_bytes, sha256
from .contracts.common import canonical_sha256
from .native_loop_admission_runtime import ACTIVE, VERSION, NativeLoopAdmissionRuntime, _ID, _need, _private
from .model_lab.declarative_limits import MAX_DATA_BYTES, MAX_ROWS
from .studio_equivalence_publication import EquivalencePublication
from .studio_bundle_publication import BundlePublication, selected_feature_origins

_MISSING=(ValueError,OSError,KeyError,TypeError,ArtifactIntegrityError,sqlite3.Error)
_PREDICTION_SCHEMA='native-loop-prediction.v3'
_FLAT_INPUT='flat_feature_csv'
_FACT_INPUT='bundle_fact_csv'
_ZIP_INPUT='bundle_archive_zip'
_SUBMITTED_FIELDS={'schema_version','submitted_input_kind','submitted_input_sha256'}


def _input_sha256(value):
    return type(value) is str and re.fullmatch('[a-f0-9]{64}',value) is not None


def _experiment_rows(summary,selected,bundle_binding=None):
    """Project an independently verified journal in its original order."""
    result=[]
    for i,attempt in enumerate(summary['attempts'],1):
        choice,scores=attempt['choice'],attempt['scores']
        status=attempt['status']
        _need(status in ('measured','failed','duplicate') and
              (status=='duplicate' or (scores is not None) is (status=='measured')))
        row=dict(number=i,candidate_id=attempt['candidate_id'],status=status,
                 technical_error=attempt['error'] if status=='failed' else None,
                 metric_id=choice['metric_id'],rule_id=choice['rule_id'],
                 recipe=choice['experiment'],seed=choice['seed'],
                 role_selected=status=='measured' and selected is not None and attempt['candidate_id']==selected,
                 model_score=scores['candidate_mean_score'] if status=='measured' else None,
                 baseline_score=scores['baseline_mean_score'] if status=='measured' else None)
        if bundle_binding is not None and choice['experiment']['feature_cols']:
            row['feature_origins']=selected_feature_origins(bundle_binding,choice['experiment']['feature_cols'])
        result.append(row)
    _need(selected is None or sum(x['role_selected'] for x in result)==1)
    return result


def _recipe_text(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(', ',': '))


def _trial_lines(rows):
    statuses={'measured':'측정 완료','failed':'기술 실패','duplicate':'같은 설계 재요청 · 측정하지 않음'}
    result=[]
    for r in rows:
        facts=[r['candidate_id'] or '후보 ID 미부여',statuses[r['status']],'지표 '+r['metric_id'],'비교 규칙 '+r['rule_id']]
        if r['role_selected']:
            facts.append('연구 역할의 동결 선택')
        if r['status']=='measured':
            facts.extend(['모델 '+str(r['model_score']),'같은 폴드의 기준선 '+str(r['baseline_score'])])
        elif r['technical_error']:
            facts.append(str(r['technical_error']))
        facts.extend(['시드 '+str(r['seed']),_recipe_text(r['recipe'])])
        if 'feature_origins' in r:
            facts.append('후보 입력 출처 (모델 순서): '+'; '.join(
                item['feature']+' ← '+('사실표' if item['source']=='fact' else '참조표')+' '+item['member']+' / '+item['column']
                for item in r['feature_origins']))
        result.append((f"제출 {r['number']}",' · '.join(facts)))
    return result


def _section(lines,markdown):
    title='탐색 실험 · 역할이 제출한 순서'
    if markdown:
        return '\n\n## '+title+'\n\n'+('\n'.join('- '+key+': '+escape(val).replace('\n',' ') for key,val in lines)
                                    or '제출된 실험 없음')+'\n'
    return '<section><h2>'+title+'</h2>'+('<ol>'+''.join('<li>'+escape(val)+'</li>' for _,val in lines)+'</ol>'
                                        if lines else '<p>제출된 실험 없음</p>')+'</section>'


class _VerifiedSnapshot:
    """Request-scoped adapters reuse existing history and report presentation only."""
    def __init__(self,runtime,pid,saved):
        self.runtime,self.pid,self.saved=runtime,pid,saved

    def read(self,pid):
        _need(pid==self.pid)
        return self.saved

    def _record_fields(self,doc,v,fields):
        # Keep old native histories and reports readable, but do not silently
        # invent the missing original upload digest. Only v3 can prove it.
        if set(doc)==fields:
            return True
        if (set(doc)!=fields|_SUBMITTED_FIELDS or doc['schema_version']!=_PREDICTION_SCHEMA
                or not _input_sha256(doc['submitted_input_sha256'])
                or type(doc['submitted_input_kind']) is not str or type(v['bundle']) is not bool):
            return False
        kind=doc['submitted_input_kind']
        if v['bundle']:
            return ((kind==_ZIP_INPUT and doc['submitted_input_sha256']==doc['input_zip'])
                    or (kind==_FACT_INPUT and doc['submitted_input_sha256']!=doc['input_zip']))
        return kind==_FLAT_INPUT


class _Single(_VerifiedSnapshot,EquivalencePublication):
    pass


class _Bundle(_VerifiedSnapshot,BundlePublication):
    pass


class NativeLoopPublication:
    def __init__(self,runtime):
        _need(type(runtime) is NativeLoopAdmissionRuntime)
        self.runtime=runtime

    def _directory(self,pid):
        _need(type(pid) is str and _ID.fullmatch(pid))
        return _private(_private(self.runtime.private_root)/pid)

    def _intent(self,pid):
        with self.runtime.registry._transaction(False) as db:
            self.runtime._check_location(db)
            row=db.execute('SELECT kind,source,authority,stage FROM loop16_runs WHERE id=?',(pid,)).fetchone()
        _need(row is not None and row[0] in ('bundle','equivalence'))
        return row

    def read(self,pid):
        try:
            v=self._read_verified_local(pid)
            self.runtime.require_published_checkpoint(pid,source=v['source_receipt'].source,
                phase='final_committed',evidence_sha256=v['final'].receipt_sha256)
            return v
        except _MISSING:
            raise ValueError('독립 저장이 확인된 최종평가 기록이 없습니다.') from None

    def _read_verified_local(self,pid):
        # Host runtime validates before the independent final-committed write.
        # No HTTP surface may call this local-only verification entry point.
        try:
            from .model_lab import app_native_loop_process as proc,declarative_native_loop_registry as reg
            from .native_loop_audit import verify_committed_native_loop_decisions
            kind,source,authority,stage=self._intent(pid)
            d=self._directory(pid)
            # No held model or measurement readback before explicit freeze/final.
            _need(stage in ('final','publication','completed','cancelled','failed') and (d/'evaluator'/'final.json').is_file())
            bundle=kind=='bundle'
            claim=(reg.bundle_loop_claimed_for_publication if bundle else reg.equivalence_loop_claimed_for_publication)(self.runtime.registry,pid)
            loader=proc.load_committed_bundle_loop_evaluation if bundle else proc.load_committed_equivalence_loop_evaluation
            v=loader(d/'evaluator',self.runtime.registry,project_id=pid)
            f,c,m=v['final'],v['confirmation'],v['manifest']
            _need((source,authority)==(v['binding'].source_binding_sha256,claim.authority.planning_sha256)
                  and f.transport_kind==c.transport_kind and f.transport_kind in ('invented_test_transport','approved_publisher_https')
                  and claim.authority.fixture_only is (f.transport_kind=='invented_test_transport')
                  and f.artifact_sha256==c.artifact_sha256==sha256(v['model_bytes']) and f.metric==c.metric==m['metric_id'])
            evidence=verify_committed_native_loop_decisions(d/'mailbox',v,v['binding'],bundle=bundle)
            v['search']=evidence['search']
            v['native_experiments']=_experiment_rows(evidence['candidates'],evidence['candidate_id'],v['binding'] if bundle else None)
            if bundle:
                v['origins']=selected_feature_origins(v['binding'],m['feature_cols'])
            v['bundle']=bundle
            return v
        except _MISSING:
            raise ValueError('검증된 반복 탐색 최종평가 기록이 없습니다.') from None

    def read_development(self,pid):
        try:
            from .native_loop_audit import load_native_loop_development_report
            kind,source,authority,_=self._intent(pid)
            with self.runtime.registry._transaction(False) as db:
                self.runtime._check_location(db)
                row=db.execute('SELECT receipt_sha256 FROM loop16_development WHERE project_id=?',(pid,)).fetchone()
            _need(row is not None)
            d=self._directory(pid)
            v=load_native_loop_development_report(d/'mailbox',d/'evaluator',self.runtime.registry,project_id=pid,bundle=kind=='bundle')
            _need((source,authority,row[0])==(v['source_binding_sha256'],v['planning_sha256'],v['receipt_sha256'])
                  and v['action']=='report_dev_results' and type(v['fixture_only']) is bool)
            self.runtime.require_published_checkpoint(pid,source=v['source_binding_sha256'],
                phase='intake_committed',evidence_sha256=v['source_receipt_sha256'])
            if v['stage']=='prefinal':
                self.runtime.require_published_checkpoint(pid,source=v['source_binding_sha256'],
                    phase='confirmation_committed',evidence_sha256=v['confirmation_receipt_sha256'])
            v['native_experiments']=_experiment_rows(v['candidates'],v.get('candidate_id'),v['binding'] if kind=='bundle' else None)
            v['bundle']=kind=='bundle'
            return v
        except _MISSING:
            raise ValueError('검증된 반복 탐색 개발 보고서가 없습니다.') from None

    def _snapshot(self,pid,v):
        return (_Bundle if v['bundle'] else _Single)(self.runtime,pid,v)

    def update_view(self,pid,view):
        status=self.runtime.status(pid)
        phase=status['stage']
        view.update(assessment_stage=phase,assessment_reason=status['reason'],native_loop_version=VERSION,
                    native_experiments=[],native_source_kind=status['source_kind'])
        if status.get('recovery_guarded') is True:
            phases=('source','intake_committed','confirmation','confirmation_committed','final','final_committed','completed','closed')
            view.update(recovery_guarded=True,
                checkpoint_phase=status.get('checkpoint_phase') if status.get('checkpoint_phase') in phases else None,
                checkpoint_waiting_phase=status.get('checkpoint_waiting_phase') if status.get('checkpoint_waiting_phase') in phases else None,
                checkpoint_blocked=status.get('checkpoint_blocked') is True)
        try:
            v=self.read_development(pid)
        except _MISSING:
            v=None
        if v is not None:
            label='development_report_completed'
            view.update(assessment_verified=False,development_report_verified=True,development_action='report_dev_results',
                        assessment_status=label,status=label,assessment_stage=v['stage'],error='',assessment_failure=None,
                        assessment_source_kind='static-lookup-bundle' if v['bundle'] else 'full-predictor-equivalence',
                        report=True,report_formats=['development_report','development_markdown'],predictions=[],
                        can_predict=False,assessment_prediction_available=False,fixture_prediction_available=False,
                        official_evaluation=False,synthetic=v['fixture_only'],fixture_only=v['fixture_only'],
                        native_experiments=v['native_experiments'],counts_toward_100=False,progress={'status':label,'stages':{}})
            return
        try:
            v=self.read(pid)
        except _MISSING:
            v=None
        if v is not None:
            saved=self._snapshot(pid,v).details(pid)
            _need(saved is not None)
            view.update(saved,status='completed',error='',assessment_failure=None,assessment_stage='publication',
                        native_experiments=v['native_experiments'],progress={'status':'completed','stages':{}})
        elif phase=='deferred':
            view.update(status='research_stopped',assessment_status=phase,error='',assessment_failure=None,
                        progress={'status':'research_stopped','stages':{}})
        elif phase in ACTIVE:
            view.update(status='running',error='',progress={'status':'running','stages':{}})
        else:
            public='cancelled' if phase=='cancelled' else 'failed'
            view.update(status=public,assessment_status='report_unverified' if phase in ('completed','reported') else phase,
                        progress={'status':public,'stages':{}})
            if phase=='failed' and status['reason_message']:
                view['error']=status['reason_message']

    def report(self,pid,kind):
        if kind in ('development_report','development_markdown'):
            v=self.read_development(pid)
            title='반복 탐색 · 개발 자료 보고서'
            note=('합성자료 · ' if v['fixture_only'] else '')+'연구 역할이 개발 결과만 보고하도록 선택했습니다. 최종 평가·새 입력 예측·공식 집계는 없습니다.'
            markup=_section(_trial_lines(v['native_experiments']),kind=='development_markdown')
            if kind=='development_markdown':
                return ('# '+title+'\n\n'+note+markup).encode(),'text/markdown','반복탐색_개발.md'
            return ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+
                    title+'</title><h1>'+title+'</h1><p>'+note+'</p>'+markup+'</html>').encode(),'text/html','반복탐색_개발.html'
        v=self.read(pid)
        content,media,name=self._snapshot(pid,v).report(pid,kind)
        if kind in ('report','markdown'):
            appendix=_section(_trial_lines(v['native_experiments']),kind=='markdown').encode()
            content=content+appendix if kind=='markdown' else content.replace(b'</html>',appendix+b'</html>')
        return content,media,name

    def predict(self,pid,feature_csv):
        v=self.read(pid)
        _need(not v['bundle'])
        return self._save_prediction(pid,v,feature_csv,submitted_input=feature_csv,submitted_kind=_FLAT_INPUT)

    def predict_bundle(self,pid,raw_archive):
        v=self.read(pid)
        _need(v['bundle'])
        return self._bundle_prediction(pid,v,raw_archive,submitted_input=raw_archive,submitted_kind=_ZIP_INPUT)

    def predict_new_fact(self,pid,new_fact_csv):
        from .model_lab.bundle_reference_snapshot import pack_new_fact
        v=self.read(pid)
        _need(v['bundle'])
        archive=pack_new_fact(self._directory(pid)/'evaluator',v['source_receipt'],new_fact_csv)
        return self._bundle_prediction(pid,v,archive,submitted_input=new_fact_csv,submitted_kind=_FACT_INPUT)

    def _bundle_prediction(self,pid,v,archive,*,submitted_input,submitted_kind):
        from .model_lab.declarative_bundle_actual_materialize import predict_bundle_features
        _need(type(archive) is bytes and 0<len(archive)<=MAX_DATA_BYTES)
        _need(type(submitted_input) is bytes and 0<len(submitted_input)<=MAX_DATA_BYTES
              and submitted_kind in (_FACT_INPUT,_ZIP_INPUT)
              and (submitted_kind!=_ZIP_INPUT or submitted_input==archive))
        csv=predict_bundle_features(archive,binding=v['binding'],expected_binding_sha256=v['binding'].binding_sha256,
            prediction_contract=v['prediction_contract'],expected_contract_sha256=v['source_receipt'].prediction_contract_sha256,
            feature_cols=tuple(v['manifest']['feature_cols']))
        return self._save_prediction(pid,v,csv,submitted_input=submitted_input,submitted_kind=submitted_kind,
                                     input_archive=archive)

    def _save_prediction(self,pid,v,feature_csv,*,submitted_input,submitted_kind,input_archive=None):
        from .model_lab.declarative_native_loop_frozen import predict_actual_frozen
        _need(type(feature_csv) is bytes and 0<len(feature_csv)<=MAX_DATA_BYTES
              and type(submitted_input) is bytes and 0<len(submitted_input)<=MAX_DATA_BYTES
              and type(submitted_kind) is str and type(v['bundle']) is bool)
        if v['bundle']:
            _need(submitted_kind in (_FACT_INPUT,_ZIP_INPUT)
                  and type(input_archive) is bytes and 0<len(input_archive)<=MAX_DATA_BYTES
                  and (submitted_kind!=_ZIP_INPUT or submitted_input==input_archive))
            provenance=dict(input_zip=sha256(input_archive),feature_projection=sha256(feature_csv),
                            prediction_contract=v['source_receipt'].prediction_contract_sha256)
        else:
            _need(submitted_kind==_FLAT_INPUT and input_archive is None and submitted_input==feature_csv)
            provenance={}
        # Hash the original, bounded bytes delivered to the app's entrypoint,
        # not a caller hash, CSV normalization, reassembled ZIP or projection.
        # Persist only the digest and input kind, never the input bytes.
        provenance.update(schema_version=_PREDICTION_SCHEMA,submitted_input_kind=submitted_kind,
                          submitted_input_sha256=sha256(submitted_input))
        snap=self._snapshot(pid,v)
        arr=predict_actual_frozen(v['model_bytes'],v['final'].artifact_sha256,feature_csv,bundle=v['bundle'])
        columns=snap._cols(v)
        _need(arr.ndim in (1,2) and 0<len(arr)<=MAX_ROWS and (1 if arr.ndim==1 else arr.shape[1])==len(columns))
        values=arr.reshape(len(arr),len(columns)).tolist()
        _need(all(math.isfinite(x) for row in values for x in row))
        directory,ident=snap._pred_dir(pid,True),uuid4().hex
        doc=dict(id=ident,created=time(),columns=columns,predictions=values,model=v['final'].artifact_sha256,
                 final=v['receipt_sha256'],**provenance)
        saved={**doc,'digest':canonical_sha256(doc)}
        raw=json_bytes(saved)
        _need(len(raw)<=MAX_DATA_BYTES)
        path=directory/(ident+'.json')
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as out:
            out.write(raw);out.flush();os.fsync(out.fileno())
        fd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try: os.fsync(fd)
        finally: os.close(fd)
        _need(snap._record(path,v)==saved)
        fixture=v['final'].transport_kind=='invented_test_transport'
        return dict(id=ident,rows=len(values),actions=None,fixture_only=fixture,synthetic=fixture,
                    official_evaluation=not fixture,provider_verified=False,native_loop_version=VERSION)

    def verify_prediction_input(self,pid,prediction_id,*,expected_input_sha256,expected_kind):
        """Read-only proof against a separately observed original submitted SHA.

        The caller must pin the actual new input and returned prediction ID
        independently. A legacy record or its own digest cannot supply those
        facts. Return only the verified canonical record digest, not input
        bytes or prediction values. Re-reading after restart never predicts.
        """
        _need(type(prediction_id) is str and _ID.fullmatch(prediction_id)
              and _input_sha256(expected_input_sha256) and type(expected_kind) is str
              and expected_kind in (_FLAT_INPUT,_FACT_INPUT,_ZIP_INPUT))
        v=self.read(pid)
        snap=self._snapshot(pid,v)
        doc=snap._record(snap._pred_dir(pid)/(prediction_id+'.json'),v)
        if not (doc.get('schema_version')==_PREDICTION_SCHEMA
                and doc['submitted_input_kind']==expected_kind
                and doc['submitted_input_sha256']==expected_input_sha256):
            raise ValueError('Original submitted prediction input evidence differs or is unavailable.')
        return doc['digest']
