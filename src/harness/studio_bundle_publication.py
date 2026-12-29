"""Read only typed, independently committed bundle measurements.

A Final score is not a deployment threshold or provider attestation. Synthetic
transport can never be described as a native real-data score. Prediction never
consults the publisher or evaluates a label; history is bound to the same model.
"""
from contextlib import suppress
import csv
from html import escape
import io
import math
import os
from pathlib import Path
import re
import stat
from time import time
from uuid import uuid4

from . import _llm_json
from ._artifact_io import ArtifactIntegrityError, json_bytes, require_plain, read_artifact_bytes, sha256
from .contracts.common import canonical_sha256
from .bundle_admission_runtime import BundleAdmissionRuntime, _ID, _need, _private
from .model_lab.declarative_limits import MAX_DATA_BYTES, MAX_ROWS

SCOPE='static_bundle_unseen_full_predictor_tuples_only'
KIND='static-lookup-bundle'
_MISSING=(ValueError,OSError,TypeError,KeyError,ArtifactIntegrityError)
_NOTE='전체 예측 입력 튜플이 서로 겹치지 않는 범위입니다. 개체·시간·통계적 독립, 실제 배포 적합성, 인코딩 후 입력의 독립은 입증하지 않습니다.'


def _csv(rows):
    stream=io.StringIO(newline='')
    csv.writer(stream,lineterminator='\n').writerows(rows)
    return stream.getvalue().encode()


def selected_feature_origins(binding,feature_cols):
    """Only the exact frozen estimator's ordered columns, not the permissible tuple or join plan."""
    descriptor=binding.bundle_descriptor
    origins={x.alias:(x.member,x.column) for x in binding.feature_lineage}
    _need(type(feature_cols) in (list,tuple) and 0<len(feature_cols)==len(set(feature_cols))
          and all(name in origins for name in feature_cols))
    return [dict(feature=name,source='fact' if origins[name][0]==descriptor.fact.member else 'lookup',
                 member=origins[name][0],column=origins[name][1]) for name in feature_cols]


class BundlePublication:
    def __init__(self,runtime):
        _need(type(runtime) is BundleAdmissionRuntime)
        self.runtime=runtime

    def _directory(self,pid):
        _need(type(pid) is str and _ID.fullmatch(pid))
        return _private(_private(self.runtime.private_root)/pid)

    def read(self,pid):
        from .model_lab.app_bundle_actual_process import load_committed_bundle_evaluation
        from .model_lab.declarative_bundle_actual_registry import bundle_claimed_for_publication
        from .bundle_actual_audit import verify_committed_bundle_decisions
        try:
            claim=bundle_claimed_for_publication(self.runtime.registry,pid)
            v=load_committed_bundle_evaluation(self._directory(pid)/'evaluator',self.runtime.registry,project_id=pid)
            final,conf=v['final'],v['confirmation']
            kind=final.transport_kind
            _need(kind in ('invented_test_transport','approved_publisher_https') and conf.transport_kind==kind
                  and claim.authority.fixture_only is (kind=='invented_test_transport')
                  and final.artifact_sha256==conf.artifact_sha256==sha256(v['model_bytes'])
                  and final.metric==conf.metric==v['manifest']['metric_id'])
            # Match the read-only admission journal with the original host claim.
            with self.runtime.registry._transaction(False) as db:
                self.runtime._check_location(db)
                row=db.execute('SELECT source,authority FROM bundle15_runs WHERE id=?',(pid,)).fetchone()
            _need(row==(v['binding'].source_binding_sha256,claim.authority.planning_sha256))
            v['origins']=selected_feature_origins(v['binding'],v['manifest']['feature_cols'])
            v['search']=verify_committed_bundle_decisions(self._directory(pid)/'mailbox',v,v['binding'])
            return v
        except _MISSING:
            raise ValueError('검증된 참조표 결합 평가 기록이 없습니다.') from None

    def read_development(self,pid):
        directory=self._directory(pid)
        with self.runtime.registry._transaction(False) as db:
            self.runtime._check_location(db)
            row=db.execute('SELECT r.source,r.authority,d.receipt_sha256 FROM bundle15_runs r JOIN bundle15_development d '
                           'ON d.project_id=r.id WHERE r.id=?',(pid,)).fetchone()
        _need(row is not None)
        from .bundle_actual_audit import load_bundle_development_report
        v=load_bundle_development_report(directory/'mailbox',directory/'evaluator',self.runtime.registry,project_id=pid)
        _need(row==(v['source_binding_sha256'],v['planning_sha256'],v['receipt_sha256']) and v['action']=='report_dev_results'
              and v['stage'] in ('freeze','prefinal') and type(v['fixture_only']) is bool)
        return v

    def development_details(self,pid):
        try:
            v=self.read_development(pid);fixture=v['fixture_only']
            return dict(assessment_verified=False,development_report_verified=True,development_action='report_dev_results',
                assessment_status='development_report_completed',assessment_stage=v['stage'],assessment_source_kind=KIND,
                can_predict=False,fixture_prediction_available=False,assessment_prediction_available=False,
                report=True,report_formats=['development_report','development_markdown'],synthetic=fixture,fixture_only=fixture,
                official_evaluation=False,provider_verified=False,counts_toward_100=False,predictions=[])
        except _MISSING:
            return None

    def development_report(self,pid,kind):
        _need(kind in ('development_report','development_markdown'))
        v=self.read_development(pid)
        a=v['search']
        origins=selected_feature_origins(v['binding'],v['feature_cols'])
        lines=[('보고 범위','합성자료 · 공식 집계 제외' if v['fixture_only'] else '개발 자료만 · 공식 집계 제외'),
               ('연구 역할 결정','모델 동결 전 개발 결과 보고' if v['stage']=='freeze' else '확인 단계 이후 개발 결과만 보고'),
               ('Search 학습 행',a['search_rows']),('Search 폴드 수',a['fold_count']),
               ('후보',v['estimator_id']),('학습 손실',v['training_objective']),('지표',v['metric_id']),
               ('개발 폴드 평균 모델 점수',a['candidate_mean_score']),('비교 규칙',v['rule_id']),
               ('개발 폴드 평균 기준선',a['baseline_mean_score']),
               ('후보 입력 출처 (모델 순서)','; '.join(o['feature']+' ← '+o['member']+' / '+o['column'] for o in origins)),
               ('미실행','최종 평가는 실행하지 않았으며 새 입력 예측을 제공하지 않습니다.'),
               ('호출 근거','제공자 모델, 토큰과 비용은 확인되지 않았습니다.')]
        title='정적 참조표 · 개발 자료 비교 보고서'
        if kind=='development_markdown':
            doc='# '+title+'\n\n'+'\n'.join('- '+k+': '+escape(str(val)).replace('\n',' ') for k,val in lines)+'\n'
            return doc.encode(),'text/markdown','참조표_개발결과.md'
        html='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+title+'</title><h1>'+title+'</h1><dl>'
        return (html+''.join('<dt>'+k+'</dt><dd>'+escape(str(val))+'</dd>' for k,val in lines)+'</dl></html>').encode(),'text/html','참조표_개발결과.html'

    def _pred_dir(self,pid,create=False):
        path=self._directory(pid)/'published-predictions'
        if create: path.mkdir(mode=0o700,exist_ok=True)
        return _private(path)

    def _record_fields(self,doc,v,fields):
        return set(doc)==fields

    def _record(self,path,v):
        info=require_plain(path)
        _need(stat.S_ISREG(info.st_mode) and info.st_nlink==1 and not info.st_mode&0o077 and info.st_uid==os.geteuid())
        doc=_llm_json.loads(read_artifact_bytes(path,limit=MAX_DATA_BYTES))
        _need(type(doc) is dict and self._record_fields(doc,v,{'id','created','columns','predictions','model','final','input_zip','feature_projection','prediction_contract','digest'})
              and path.stem==doc['id'] and _ID.fullmatch(doc['id'])
              and doc['digest']==canonical_sha256({k:value for k,value in doc.items() if k!='digest'})
              and all(type(doc[k]) is str and re.fullmatch('[0-9a-f]{64}',doc[k]) for k in ('input_zip','feature_projection'))
              and doc['prediction_contract']==v['source_receipt'].prediction_contract_sha256
              and doc['final']==v['receipt_sha256'] and doc['model']==v['final'].artifact_sha256
              and type(doc['created']) in (int,float) and math.isfinite(doc['created'])
              and self._cols(v)==doc['columns'] and type(doc['predictions']) is list and 0<len(doc['predictions'])<=MAX_ROWS)
        for row in doc['predictions']:
            _need(type(row) is list and len(row)==len(doc['columns'])
                  and all(type(x) in (int,float) and math.isfinite(x) for x in row))
        return doc

    @staticmethod
    def _cols(v):
        m=v['manifest']
        if m['task']=='multiclass':
            return ['probability_'+str(i+1) for i in range(len(m['classes']))]
        return ['positive_class_probability' if m['task']=='binary' else 'prediction']

    def _history(self,pid,v):
        try: d=self._pred_dir(pid)
        except FileNotFoundError: return []
        history=[]
        for p in d.glob('*.json'):
            with suppress(*_MISSING):
                doc=self._record(p,v)
                history.append(dict(id=doc['id'],created=doc['created']))
        return sorted(history,key=lambda x:x['created'],reverse=True)

    def details(self,pid):
        try:
            v=self.read(pid)
            from .model_lab.bundle_reference_snapshot import reference_snapshot_available
            f=v['final']; m=v['manifest']; fixture=f.transport_kind=='invented_test_transport'
            return dict(assessment_verified=True,fixture_only=fixture,synthetic=fixture,official_evaluation=not fixture,
                assessment_status='fixture_final_committed' if fixture else 'app_owned_final_committed',
                assessment_source_kind=KIND,claim_scope=SCOPE,retained_reference_available=reference_snapshot_available(self._directory(pid)/'evaluator',v['source_receipt']),selected_features=v['origins'],lookup_feature_selected=any(x['source']=='lookup' for x in v['origins']),report=True,fixture_prediction_available=fixture,
                assessment_prediction_available=True,can_predict=not fixture,report_formats=['report','markdown','template'],
                predictions=self._history(pid,v),evaluation_attempt=None if fixture else 'score_recorded',
                assessment_result=dict(metric_id=f.metric,training_objective=m['training_objective'],rows=f.rows,score=f.model_score,baseline_rule_id=m['rule_id'],
                                       baseline_score=f.baseline_score,passed=None),
                provider_verified=False,counts_toward_100=False,
                count_status='synthetic_excluded' if fixture else 'requires_separate_end_to_end_verification')
        except _MISSING: return None

    def report(self,pid,kind):
        if kind in ('development_report','development_markdown'):
            return self.development_report(pid,kind)
        v=self.read(pid)
        f,c,m=v['final'],v['confirmation'],v['manifest']
        if kind in ('template','input_template.csv'):
            fact=v['binding'].bundle_descriptor.fact
            return _csv([[c.name for c in fact.descriptor.columns if c.role!='outcome']]),'text/csv',fact.member.rsplit('/',1)[-1]
        if type(kind) is str and _ID.fullmatch(kind):
            doc=self._record(self._pred_dir(pid)/(kind+'.json'),v)
            return _csv([doc['columns'],*doc['predictions']]),'text/csv','정적참조표_예측결과.csv'
        _need(kind in ('report','markdown'))
        constant=_llm_json.loads(v['model_bytes'])['baseline']['prediction']
        fact=v['binding'].bundle_descriptor.fact
        steps=v['binding'].join_plan.joins
        display=lambda origin: origin['feature']+' ← '+origin['member']+' / '+origin['column']
        lookup=[display(o) for o in v['origins'] if o['source']=='lookup']
        rows=[('구분','합성자료 연결 시험 · 공식 집계 제외' if f.transport_kind=='invented_test_transport' else '실자료 · 앱의 일회 최종 평가'),
              ('분할 범위','승인된 원래 전체 입력 튜플이 다른 사실표 행. 모델 입력 일부만 선택한 경우 선택된 값은 집합 간 반복될 수 있습니다.'),
              ('원본 판본','등록한 원본 ZIP과 각 참조표의 바이트 식별값을 대조했습니다.'),
              ('원본 사실표 행',v['source_receipt'].join.fact_rows),
              ('참조표별 결합 결과','; '.join(f'{step.member}: 일치 {step.matched} / 불일치 {step.unmatched}' for step in v['source_receipt'].join.steps)),('예측 대상',m['target_col']),('입력 열',', '.join(m['feature_cols'])),
              ('동결 입력 출처 (모델 순서)', '; '.join(display(o) for o in v['origins'])),
              ('채택한 참조표 특성','; '.join(lookup) if lookup else '없음. 결합은 수행했으나 동결 모델은 사실표 특성만 사용합니다.'),
              ('결합 기준', '; '.join(f'{fact.member} / {j.fact_key} = {j.lookup_member} / {j.lookup_key} ({j.cardinality}, {j.unmatched})' for j in steps)),
              ('새 입력 ZIP',f'{fact.member}: 타깃을 뺀 새 사실표. 같은 판본의 참조표 원본을 그대로 포함: '+', '.join(x.lookup_member for x in steps)+'. 결과는 새 사실표의 행 순서를 따릅니다.'),
              ('Search 학습 행',m['training_rows']),('Search 폴드 수',v['search']['fold_count']),
              ('Search 폴드 평균 모델 점수',v['search']['candidate_mean_score']),('Search 폴드 평균 기준선',v['search']['baseline_mean_score']),('동결 모델',m['estimator_id']),
              ('학습 손실',m['training_objective']),('등록 지표',f.metric),
              ('비교 규칙',m['rule_id']),('고정 기준선 예측값',str(constant)),('클래스 순서',str(m['classes'])),
              ('Confirmation 평가 행',c.rows),('Confirmation 모델 점수',c.model_score),('Confirmation 기준선',c.baseline_score),
              ('최종 평가 행',f.rows),('최종 모델 점수',f.model_score),('최종 기준선',f.baseline_score),
              ('최종 판단','동일한 동결 모델을 최종 평가하라는 연구 역할 결정. 최종 배포 통과 기준은 별도로 검증하지 않았습니다.'),
              ('호출 근거','앱 역할 요청과 응답. 실제 제공자 모델, 토큰 수와 비용은 미확인입니다.')]
        if f.transport_kind!='invented_test_transport':
            rows.append(('100건 집계','자동 집계하지 않습니다. 서로 다른 실자료·실제 역할 응답·보고서와 동일 모델의 타깃 없는 예측·재시작 검증을 별도로 확인해야 합니다.'))
        if kind=='markdown':
            md='# 정적 참조표 결합 평가\n\n'+'\n'.join('- '+k+': '+escape(str(x)).replace('\n',' ') for k,x in rows)+'\n\n'+_NOTE+'\n'
            return md.encode(),'text/markdown','정적참조표_평가.md'
        html=("<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
              "<title>정적 참조표 결합 평가</title><style>body{font:16px/1.6 system-ui;max-width:56rem;margin:auto;padding:1rem}"
              "th,td{text-align:left;padding:.4rem;border-bottom:1px solid #ccc}</style><h1>정적 참조표 결합 평가</h1><table>"+
              ''.join('<tr><th>'+escape(k)+'</th><td>'+escape(str(x))+'</td></tr>' for k,x in rows)+'</table><p>'+_NOTE+'</p></html>')
        return html.encode(),'text/html','정적참조표_평가.html'

    def predict_new_fact(self,pid,new_fact_csv):
        from .model_lab.bundle_reference_snapshot import pack_new_fact
        v=self.read(pid)
        archive=pack_new_fact(self._directory(pid)/'evaluator',v['source_receipt'],new_fact_csv)
        return self._predict_bundle(pid,archive,v)

    def predict_bundle(self,pid,raw_archive):
        return self._predict_bundle(pid,raw_archive,self.read(pid))

    def _predict_bundle(self,pid,raw_archive,v):
        from .model_lab.declarative_bundle_actual_frozen import predict_actual_frozen
        from .model_lab.declarative_bundle_actual_materialize import predict_bundle_features
        _need(type(raw_archive) is bytes and 0<len(raw_archive)<=MAX_DATA_BYTES)
        feature_csv=predict_bundle_features(raw_archive,binding=v['binding'],expected_binding_sha256=v['binding'].binding_sha256,
            prediction_contract=v['prediction_contract'],expected_contract_sha256=v['source_receipt'].prediction_contract_sha256,
            feature_cols=tuple(v['manifest']['feature_cols']))
        arr=predict_actual_frozen(v['model_bytes'],v['final'].artifact_sha256,feature_csv)
        columns=self._cols(v)
        _need(arr.ndim in (1,2) and 0<len(arr)<=MAX_ROWS and (1 if arr.ndim==1 else arr.shape[1])==len(columns))
        values=arr.reshape(len(arr),len(columns)).tolist()
        _need(all(math.isfinite(x) for row in values for x in row))
        d=self._pred_dir(pid,True); ident=uuid4().hex
        doc=dict(id=ident,created=time(),columns=columns,predictions=values,model=v['final'].artifact_sha256,final=v['receipt_sha256'],input_zip=sha256(raw_archive),feature_projection=sha256(feature_csv),
                 prediction_contract=v['source_receipt'].prediction_contract_sha256)
        raw=json_bytes({**doc,'digest':canonical_sha256(doc)})
        _need(len(raw)<=MAX_DATA_BYTES)
        path=d/(ident+'.json')
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as out:
            out.write(raw);out.flush();os.fsync(out.fileno())
        dirfd=os.open(d,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try: os.fsync(dirfd)
        finally: os.close(dirfd)
        self._record(path,v)
        fixture=v['final'].transport_kind=='invented_test_transport'
        return dict(id=ident,rows=len(values),actions=None,fixture_only=fixture,synthetic=fixture,official_evaluation=not fixture,
                    provider_verified=False,assessment_source_kind=KIND,claim_scope=SCOPE)
