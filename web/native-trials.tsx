import type {NativeTrial} from './api'

export function NativeTrials({rows}:{rows:NativeTrial[]}){
  return <section aria-label="개발 실험 기록">
    <h3>개발 실험 · 제출 순서</h3>
    <p>동일한 개발 폴드에서 비교한 기록입니다. 점수순으로 정렬하지 않습니다.</p>
    {rows.length===0&&<p>제출된 실험이 없습니다.</p>}
    <ol>{rows.map(r=><li key={r.number} className="well">
      <strong>{r.recipe.estimator_id||'정해진 모델 없음'}</strong> · {r.status==='measured'?'측정 완료':r.status==='failed'?'기술 실패':'이미 제출한 설계 · 재측정 없음'}
      {r.role_selected&&<p>연구 역할이 동결하도록 선택한 후보</p>}
      <div>후보 ID: <code>{r.candidate_id||'미부여'}</code></div>
      <div>지표: {r.metric_id} · 기준선: {r.rule_id}</div>
      {r.status==='measured'&&<p>모델 {r.model_score} / 같은 폴드의 기준선 {r.baseline_score}</p>}
      {r.status==='failed'&&<p>{r.technical_error==='invalid_numeric_recipe'?'제출한 설계가 승인된 기술 조건과 다릅니다.':['candidate_metric_failed','candidate_score_invalid'].includes(r.technical_error||'')?'점수를 계산하지 못했습니다.':'학습 또는 입력 변환을 완료하지 못했습니다.'} 측정값이 없습니다.</p>}
      <details><summary>제출한 설계</summary>
        <p>학습 손실: {r.recipe.objective||'미확정'} · 시드: {r.seed}</p>
        <p>입력(지정 순서): {r.recipe.feature_cols.join(', ')}</p>
        {r.feature_origins&&<div>후보 입력 출처 (모델 순서)<ol>{r.feature_origins.map(o=><li key={o.feature}>
          {o.feature} ← {o.source==='fact'?'사실표':'참조표'} {o.member} / {o.column}</li>)}</ol></div>}
        <p style={{overflowWrap:'anywhere'}}>설정: {JSON.stringify(r.recipe.params)}<br/>
          입력 변환: {JSON.stringify(r.recipe.preprocessing)}</p>
      </details>
    </li>)}</ol>
  </section>
}
