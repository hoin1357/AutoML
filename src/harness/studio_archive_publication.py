"""Archive receipt publication and label-free frozen prediction.

All measured claims are read through the isolated evaluator's keyless
committed-result verifier. No source body, fit, new score or launch.
"""
from __future__ import annotations

import csv
from html import escape
import io
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from time import time
from uuid import uuid4

from . import _llm_json
from ._artifact_io import ArtifactIntegrityError,json_bytes,read_artifact_bytes,require_plain,sha256
from .assessment_host import AssessmentHostRegistry
from .contracts.common import canonical_sha256
from .model_lab.declarative_limits import MAX_DATA_BYTES,MAX_ROWS
from .model_lab.app_archive_evaluator_process import load_committed_archive_evaluation
from .model_lab.declarative_archive_frozen import (
    predict_archive_frozen,read_archive_frozen_manifest,read_archive_baseline_manifest,
)

_ID=re.compile(r"[a-f0-9]{32}\Z")
_SHA=re.compile(r"[a-f0-9]{64}\Z")
_UNAVAILABLE=(OSError,ValueError,TypeError,KeyError,AttributeError,ArtifactIntegrityError,sqlite3.Error,OverflowError)
_MAX_PRED=32*1024*1024
_KIND="retrospective-archive-derived"


def _id(value):
    if type(value) is not str or not _ID.fullmatch(value):raise ValueError("Invalid archive publication identity.")
    return value


def _private(path):
    info=require_plain(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_mode&0o077:raise ValueError("Private archive publication directory required.")
    return path


class ArchivePublication:
    def __init__(self,registry,read_committed,prediction_root):
        if type(registry) is not AssessmentHostRegistry or not callable(read_committed):
            raise ValueError("Require pinned archive evaluator metadata resolver.")
        self.registry,self._load=registry,read_committed
        self.root=_private(Path(prediction_root).absolute())

    def read(self,project_id):
        try:
            project_id=_id(project_id)
            directory=self._load(project_id)
            if not isinstance(directory,Path):raise ValueError("Require exact private evaluator state directory.")
            value=load_committed_archive_evaluation(directory,self.registry,project_id)
            final=value["final"]
            if (type(final.fixture_only) is not bool or final.synthetic is not final.fixture_only
                    or final.official_evaluation is not (not final.fixture_only) or final.provider_verified is not False):
                raise ValueError("Inconsistent verified archive publication status.")
            return value
        except _UNAVAILABLE:
            raise ValueError("검증된 회고적 시계열 평가 기록이 없습니다.") from None

    def _dir(self,project_id,*,create=False):
        _private(self.root)
        directory=self.root/_id(project_id)
        if create:directory.mkdir(mode=0o700,exist_ok=True)
        return _private(directory)

    @staticmethod
    def _record(path,value):
        info=require_plain(path)
        if not stat.S_ISREG(info.st_mode) or info.st_mode&0o077:raise ValueError("Invalid private prediction file.")
        doc=_llm_json.loads(read_artifact_bytes(path,limit=_MAX_PRED))
        if (type(doc) is not dict or set(doc)!={"id","created","input_sha256","receipt_sha256","model_sha256",
                "predictions","result_sha256"} or doc["id"]!=path.stem or not _ID.fullmatch(doc["id"])
                or type(doc["created"]) not in (int,float) or not math.isfinite(doc["created"])
                or type(doc["input_sha256"]) is not str or not _SHA.fullmatch(doc["input_sha256"])
                or doc["receipt_sha256"]!=value["receipt_sha256"] or doc["model_sha256"]!=value["manifest"].model_sha256
                or type(doc["predictions"]) is not list or not 1<=len(doc["predictions"])<=MAX_ROWS
                or any(type(x) not in (int,float) or not math.isfinite(x) for x in doc["predictions"])
                or canonical_sha256({k:v for k,v in doc.items() if k!="result_sha256"})!=doc["result_sha256"]):
            raise ValueError("Archive prediction output differs from its verified fixture/model.")
        return doc

    def _history(self,project_id,value):
        try:directory=self._dir(project_id)
        except FileNotFoundError:return []
        history=[]
        for path in directory.glob("*.json"):
            try:
                doc=self._record(path,value)
                history.append({"id":doc["id"],"created":doc["created"]})
            except _UNAVAILABLE:continue
        return sorted(history,key=lambda item:item["created"],reverse=True)

    def details(self,project_id):
        try:
            evidence=self.read(project_id)
            final=evidence["final"]
            history=self._history(project_id,evidence) if final.passed else []
        except _UNAVAILABLE:return None
        return {"assessment_verified":True,"assessment_status":"fixture_final_committed" if final.fixture_only else "app_owned_final_committed",
            "fixture_only":final.fixture_only,"synthetic":final.synthetic,"official_evaluation":final.official_evaluation,"provider_verified":False,
            "assessment_source_kind":_KIND,"claim_scope":"retrospective_same_period_archive",
            "archive_clock_format":evidence["dev_receipt"].clock_format,"report":True,"fixture_prediction_available":final.fixture_only and final.passed,
            "assessment_prediction_available":final.passed,"report_formats":["report","markdown"]+(["template"] if final.passed else []),
            "predictions":history,"assessment_result":{"metric_id":final.metric_id,"lower_is_better":True,
                "rows":final.rows,"score":final.score,"baseline_rule_id":final.baseline_rule_id,
                "baseline_score":final.baseline_score,"baseline_gain":final.baseline_gain,"passed":final.passed}}

    @staticmethod
    def _model_info(evidence):
        manifest=evidence["manifest"]
        return read_archive_frozen_manifest(evidence["model_bytes"],manifest.model_sha256,manifest.model_binding)

    def _report_rows(self,value):
        c,f=value["confirmation"],value["final"]
        manifest=value["manifest"];method=value["method"];receipt=value["dev_receipt"]
        info=self._model_info(value)
        clock=receipt
        rows=[("구분","합성 fixture 회귀 검증 · 실제자료·공식 평가 아님" if f.fixture_only else "실자료 · 회고적 아카이브 독립 평가"),
              ("평가 범위","retrospective_same_period_archive"),("정책","하나의 원본을 문서의 관측 날짜 순서로 분리. 과거 자료에 대한 회고적 같은 기간 관계 추정이며 미래 예측이나 실시간 특성 사용 가능성을 증명하지 않음"),
              ("동결 모델",info["estimator_id"]),("모델 학습 손실",info["objective"].upper()),("예측 대상",info["target_col"]),
              ("입력 열",", ".join(info["feature_cols"])),("모델 학습 Search 행",str(info["training_rows"])),
              ("전체 원본 행",str(receipt.full_source.rows)),("연구 구간 개발 행",str(receipt.full_development.rows)),
              ("간격 등 제외 행",str(receipt.excluded.rows)),
              ("등록 지표",f.metric_id.upper()),("동결 기준일",clock.freeze_cutoff),
              ("Confirmation 구간",clock.confirmation_start+" ~ "+clock.confirmation_end),
              ("최종 구간",clock.final_start+" ~ "+clock.final_end),
              ("관측 날짜 열",clock.observation_date_col),("관측 날짜 원본 형식",clock.clock_format),
              ("관측일 분할 기준","원본에 표기된 달력 날짜별로 묶어 분할. 구간 경계는 ISO YYYY-MM-DD이며, 시간대·UTC 환산·실제 정보 공개 시점을 추정하지 않습니다."),
              ("Confirmation 행",str(c.rows)),
              ("Confirmation 오차",str(c.score)),("최종 평가 행",str(f.rows)),("최종 평가 오차",str(f.score)),
              ("통과 여부","통과" if f.passed else "미통과")]
        if f.baseline_rule_id is not None:
            baseline=read_archive_baseline_manifest(value["baseline_bytes"],manifest.baseline_sha256,manifest.baseline_binding)
            rows.extend([("비교 기준 규칙",f.baseline_rule_id),("비교 규칙의 실제 상수 예측값",str(baseline["prediction"])),
                ("최종 기준선 오차",str(f.baseline_score)),("기준선 대비 오차 감소량",str(f.baseline_gain))])
        # The final/confirmation results were independently verified against
        # this method; the criterion is app-registered research intent.
        criterion=("최대 오차 "+str(method.max_score) if method.criterion_mode=="absolute"
                   else "기준선 대비 절대 오차 감소량 "+str(method.min_gain)+" 이상")
        rows.append(("등록 평가 조건",criterion))
        return rows

    @staticmethod
    def _csv(rows):
        stream=io.StringIO(newline="")
        writer=csv.writer(stream,lineterminator="\n");writer.writerows(rows)
        return stream.getvalue().encode()

    def report(self,project_id,kind):
        value=self.read(project_id)
        if kind in ("report","markdown"):
            rows=self._report_rows(value)
            note="회고적 같은 기간 자료의 수치 관계 추정입니다. 새 입력은 저장된 동일 모델로 계산하며, 미래 예측이나 관측 시점의 실제 특성·정답 이용 가능성을 검증하지 않습니다."
            if kind=="markdown":
                return ("# 회고적 시계열 검증 보고서\n\n"+"\n".join(f"- {key}: {text}" for key,text in rows)+"\n\n"+note).encode(),"text/markdown","회고적_시계열평가.md"
            body="".join("<tr><th>"+escape(key)+"</th><td>"+escape(text)+"</td></tr>" for key,text in rows)
            html=("<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>회고적 시계열 검증</title>"
                  "<style>body{font:16px system-ui,sans-serif;color:#173042;max-width:920px;margin:36px auto;padding:20px}"
                  "th,td{padding:8px;text-align:left;border-bottom:1px solid #dce5eb}th{color:#456277}table{width:100%}</style></head>"
                  "<body><h1>회고적 시계열 검증 보고서</h1><table>"+body+"</table><p>"+escape(note)+"</p></body></html>")
            return html.encode(),"text/html","회고적_시계열평가.html"
        if not value["final"].passed:raise ValueError("Archive fixture did not pass the registered gate.")
        if kind in ("template","input_template.csv"):
            return self._csv([self._model_info(value)["feature_cols"]]),"text/csv","회고적_시계열예측입력.csv"
        if type(kind) is str and _ID.fullmatch(kind):
            doc=self._record(self._dir(project_id)/(kind+".json"),value)
            return self._csv([["row","prediction","fixture_only","assessment_source_kind","claim_scope"]]+
                [[i+1,x,str(value["final"].fixture_only).lower(),_KIND,"retrospective_same_period_archive"] for i,x in enumerate(doc["predictions"])]),"text/csv","회고적_시계열예측결과.csv"
        raise ValueError("No matching archive publication.")

    def predict(self,project_id,feature_csv):
        value=self.read(project_id)
        if (not value["final"].passed or type(feature_csv) is not bytes or not 0<len(feature_csv)<=MAX_DATA_BYTES):
            raise ValueError("Require verified passing archive receipt and label-free feature bytes.")
        manifest=value["manifest"]
        predicted=predict_archive_frozen(value["model_bytes"],manifest.model_sha256,manifest.model_binding,feature_csv)
        results=[float(x) for x in predicted]
        if not 1<=len(results)<=MAX_ROWS or any(not math.isfinite(x) for x in results):
            raise ValueError("Invalid frozen archive predictions.")
        ident=uuid4().hex
        path=self._dir(project_id,create=True)/(ident+".json")
        payload={"id":ident,"created":time(),"input_sha256":sha256(feature_csv),
                 "receipt_sha256":value["receipt_sha256"],"model_sha256":manifest.model_sha256,"predictions":results}
        raw=json_bytes({**payload,"result_sha256":canonical_sha256(payload)})
        if len(raw)>_MAX_PRED:raise ValueError("Archive predictions exceed result bounds.")
        fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY|getattr(os,"O_NOFOLLOW",0),0o600)
        with os.fdopen(fd,"wb") as stream:
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        df=os.open(path.parent,os.O_RDONLY|getattr(os,"O_DIRECTORY",0))
        try:os.fsync(df)
        finally:os.close(df)
        self._record(path,value)
        return {"id":ident,"rows":len(results),"actions":None,"fixture_only":value["final"].fixture_only,"synthetic":value["final"].synthetic,
                "official_evaluation":value["final"].official_evaluation,"provider_verified":False,"assessment_source_kind":_KIND,"claim_scope":"retrospective_same_period_archive"}
