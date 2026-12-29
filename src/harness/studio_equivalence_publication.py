"""Read only typed, independently committed tuple-holdout measurements.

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
from .equivalence_admission_runtime import EquivalenceAdmissionRuntime, _ID, _need, _private
from .model_lab.declarative_limits import MAX_DATA_BYTES, MAX_ROWS

SCOPE='unseen_full_predictor_tuples_only'
KIND='full-predictor-equivalence'
_MISSING=(ValueError,OSError,TypeError,KeyError,ArtifactIntegrityError)
_NOTE='전체 예측 입력 튜플이 서로 겹치지 않는 범위입니다. 개체·시간·통계적 독립, 실제 배포 적합성, 인코딩 후 입력의 독립은 입증하지 않습니다.'


def _csv(rows):
    stream=io.StringIO(newline='')
    csv.writer(stream,lineterminator='\n').writerows(rows)
    return stream.getvalue().encode()


class EquivalencePublication:
    def __init__(self,runtime):
        _need(type(runtime) is EquivalenceAdmissionRuntime)
        self.runtime=runtime

    def _directory(self,pid):
        _need(type(pid) is str and _ID.fullmatch(pid))
        return _private(_private(self.runtime.private_root)/pid)

    def read(self,pid):
        from .model_lab.app_equivalence_actual_process import load_committed_equivalence_evaluation
        from .model_lab.declarative_equivalence_registry import equivalence_claimed_for_publication
        from .equivalence_actual_audit import verify_committed_equivalence_decisions
        try:
            claim=equivalence_claimed_for_publication(self.runtime.registry,pid)
            v=load_committed_equivalence_evaluation(self._directory(pid)/'evaluator',self.runtime.registry,project_id=pid)
            final,conf=v['final'],v['confirmation']
            kind=final.transport_kind
            _need(kind in ('invented_test_transport','approved_publisher_https') and conf.transport_kind==kind
                  and claim.authority.fixture_only is (kind=='invented_test_transport')
                  and final.artifact_sha256==conf.artifact_sha256==sha256(v['model_bytes'])
                  and final.metric==conf.metric==v['manifest']['metric_id'])
            v['search']=verify_committed_equivalence_decisions(self._directory(pid)/'mailbox',v,v['binding'])
            return v
        except _MISSING:
            raise ValueError('검증된 튜플 분리 평가 기록이 없습니다.') from None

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
        _need(type(doc) is dict and self._record_fields(doc,v,{'id','created','columns','predictions','model','final','digest'})
              and path.stem==doc['id'] and _ID.fullmatch(doc['id'])
              and doc['digest']==canonical_sha256({k:value for k,value in doc.items() if k!='digest'})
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
            f=v['final']; m=v['manifest']; fixture=f.transport_kind=='invented_test_transport'
            return dict(assessment_verified=True,fixture_only=fixture,synthetic=fixture,official_evaluation=not fixture,
                assessment_status='fixture_final_committed' if fixture else 'app_owned_final_committed',
                assessment_source_kind=KIND,claim_scope=SCOPE,report=True,fixture_prediction_available=fixture,
                assessment_prediction_available=True,can_predict=not fixture,report_formats=['report','markdown','template'],
                predictions=self._history(pid,v),evaluation_attempt=None if fixture else 'score_recorded',
                assessment_result=dict(metric_id=f.metric,training_objective=m['training_objective'],rows=f.rows,score=f.model_score,baseline_rule_id=m['rule_id'],
                                       baseline_score=f.baseline_score,passed=None),
                provider_verified=False,counts_toward_100=False,
                count_status='synthetic_excluded' if fixture else 'requires_separate_end_to_end_verification')
        except _MISSING: return None

    def report(self,pid,kind):
        v=self.read(pid)
        f,c,m=v['final'],v['confirmation'],v['manifest']
        if kind in ('template','input_template.csv'):
            return _csv([m['feature_cols']]),'text/csv','튜플_예측입력.csv'
        if type(kind) is str and _ID.fullmatch(kind):
            doc=self._record(self._pred_dir(pid)/(kind+'.json'),v)
            return _csv([doc['columns'],*doc['predictions']]),'text/csv','튜플_예측결과.csv'
        _need(kind in ('report','markdown'))
        constant=_llm_json.loads(v['model_bytes'])['baseline']['prediction']
        rows=[('구분','합성자료 연결 시험 · 공식 집계 제외' if f.transport_kind=='invented_test_transport' else '실자료 · 앱의 일회 최종 평가'),
              ('분할 범위',SCOPE),('예측 대상',m['target_col']),('입력 열',', '.join(m['feature_cols'])),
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
            md='# 예측 입력 튜플 분리 평가\n\n'+'\n'.join('- '+k+': '+escape(str(x)).replace('\n',' ') for k,x in rows)+'\n\n'+_NOTE+'\n'
            return md.encode(),'text/markdown','튜플_평가.md'
        html=("<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
              "<title>예측 입력 튜플 분리 평가</title><style>body{font:16px/1.6 system-ui;max-width:56rem;margin:auto;padding:1rem}"
              "th,td{text-align:left;padding:.4rem;border-bottom:1px solid #ccc}</style><h1>예측 입력 튜플 분리 평가</h1><table>"+
              ''.join('<tr><th>'+escape(k)+'</th><td>'+escape(str(x))+'</td></tr>' for k,x in rows)+'</table><p>'+_NOTE+'</p></html>')
        return html.encode(),'text/html','튜플_평가.html'

    def predict(self,pid,feature_csv):
        from .model_lab.declarative_equivalence_actual_frozen import predict_actual_frozen
        v=self.read(pid)
        _need(type(feature_csv) is bytes and 0<len(feature_csv)<=MAX_DATA_BYTES)
        arr=predict_actual_frozen(v['model_bytes'],v['final'].artifact_sha256,feature_csv)
        columns=self._cols(v)
        _need(arr.ndim in (1,2) and 0<len(arr)<=MAX_ROWS and (1 if arr.ndim==1 else arr.shape[1])==len(columns))
        values=arr.reshape(len(arr),len(columns)).tolist()
        _need(all(math.isfinite(x) for row in values for x in row))
        d=self._pred_dir(pid,True); ident=uuid4().hex
        doc=dict(id=ident,created=time(),columns=columns,predictions=values,model=v['final'].artifact_sha256,final=v['receipt_sha256'])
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
