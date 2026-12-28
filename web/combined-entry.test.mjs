import test from 'node:test'
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath} from 'node:url'
import {buildSync} from 'esbuild'
import {createElement} from 'react'
import {renderToStaticMarkup} from 'react-dom/server'

const require=createRequire(import.meta.url)
const built=buildSync({entryPoints:[fileURLToPath(new URL('./combined.tsx',import.meta.url))],
  bundle:true,write:false,platform:'node',packages:'external'})
const module={exports:{}}
new Function('require','module','exports',built.outputFiles[0].text)(require,module,module.exports)
const {CombinedCardList,CombinedEntry,combinedStartBody,AdmissionReason,RecoveryCheckpointStatus}=module.exports
const sample={handle:'a'.repeat(64),name:'Invented approved source',message:'Invented accepted goal',
  research_mode:'guided',fixture_only:true,model:'gpt-6.2-astra',effort:'ultra',max_calls:24,
  max_seconds:180,available:true}
const noop=()=>{}

test('approved source shows separate metadata entry and synthetic label',()=>{
  const markup=renderToStaticMarkup(createElement(CombinedCardList,{cards:[sample],disabled:false,select:noop}))
  assert.match(markup,/승인된 공개 원본에서 시작/)
  assert.match(markup,/평가자만 취득해 개발 자료와 독립평가 자료로 분리/)
  assert.match(markup,/합성 검증용 · 실제 데이터 아님/)
  assert.match(markup,/연구 범위 확인/)
  assert.doesNotMatch(markup.replace('xmlns="http://www.w3.org/2000/svg"',''),/type="file"|http:\/\/|https:\/\//)
})
test('consent payload has only the approved browser fields',()=>{
  assert.deepEqual(combinedStartBody(sample),{name:sample.name,message:sample.message,research_mode:'guided',consent:true})
})
test('spent approval and active work disable the source card',()=>{
  for(const [card,disabled] of [[{...sample,available:false},false],[sample,true]]){
    const markup=renderToStaticMarkup(createElement(CombinedCardList,{cards:[card],disabled,select:noop}))
    assert.match(markup,/disabled=""/)
  }
  assert.equal(renderToStaticMarkup(createElement(CombinedEntry,{disabled:false,onProject:noop})),'')
})

test('archive card explicitly limits claims to retrospective same-period relationships',()=>{
  const markup=renderToStaticMarkup(createElement(CombinedCardList,{cards:[sample],disabled:false,select:noop,kind:'archive'}))
  assert.match(markup,/승인된 회고적 시계열 원본/)
  assert.match(markup,/기록된 같은 기간의 수치 관계를 회고적으로 검증/)
  assert.match(markup,/미래 예측이나 실시간 특성 이용 가능성을 확인하지 않습니다/)
  assert.match(markup,/합성 검증용/)
  assert.equal(renderToStaticMarkup(createElement(CombinedEntry,{disabled:false,onProject:noop,kind:'archive'})),'')
})

test('terminal admission displays only the app-projected diagnostic, never the raw reason',()=>{
  const failure={status:'failed',reason:'INVENTED_PRIVATE_RAW_REASON',reason_message:'원본 취득 원장이 확정 영수증 없이 종료됐어요.'}
  const markup=renderToStaticMarkup(createElement(AdmissionReason,{admission:failure}))
  assert.match(markup,/원본 취득 원장이 확정 영수증 없이 종료됐어요/)
  assert.doesNotMatch(markup,/INVENTED_PRIVATE_RAW_REASON/)
  assert.equal(renderToStaticMarkup(createElement(AdmissionReason,{admission:{status:'acquiring',reason_message:'not terminal'}})),'')
  assert.equal(renderToStaticMarkup(createElement(AdmissionReason,{admission:{status:'failed',reason:'INVENTED_PRIVATE_RAW_REASON'}})),'')
})

test('equivalence card states tuple-only scope and separates invented results',()=>{
  const html=renderToStaticMarkup(createElement(CombinedCardList,{cards:[sample],kind:'equivalence',disabled:false,select:noop}))
  assert.match(html,/예측 입력 튜플/)
  assert.match(html,/개체·시간·통계적 독립성을 입증하지 않습니다/)
  assert.match(html,/합성 검증용 · 실제 데이터 아님/)
})

test('bundle card separates the joined dataset from the estimator-selected lookup features',()=>{
  const html=renderToStaticMarkup(createElement(CombinedCardList,{cards:[sample],kind:'bundle',disabled:false,select:noop}))
  assert.match(html,/승인된 정적 참조표 결합 연구/)
  assert.match(html,/동결 모델이 실제 선택한 참조표 특성/)
  assert.match(html,/합성 검증용/)
})


test('checkpoint status has fixed technical labels and hides phase pins and arbitrary strings',()=>{
  const screen=view=>renderToStaticMarkup(createElement(RecoveryCheckpointStatus,{view}))
  assert.equal(screen({recovery_guarded:false,checkpoint_waiting_phase:'source'}),'')
  let html=screen({recovery_guarded:true,checkpoint_waiting_phase:'confirmation',checkpoint_phase:'intake_committed'})
  assert.match(html,/확인 평가 권한의 독립 저장 확인을 기다리고 있어요/)
  assert.match(html,/원본 취득 기록/)
  html=screen({recovery_guarded:true,checkpoint_blocked:true,checkpoint_phase:'PRIVATE_CANARY',checkpoint_waiting_phase:'toString',raw_error:'secret'})
  assert.match(html,/같은 권한을 다시 요청하지 않습니다/)
  assert.doesNotMatch(html,/PRIVATE_CANARY|toString|secret/)
  html=screen({recovery_guarded:true,checkpoint_phase:'final_committed'})
  assert.match(html,/실제 새 입력 예측과 재시작 검증은 별도로 확인/)
})
