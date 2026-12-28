import test from 'node:test'
import assert from 'node:assert/strict'
import {createRequire} from 'node:module'
import {fileURLToPath} from 'node:url'
import {buildSync} from 'esbuild'
import {createElement} from 'react'
import {renderToStaticMarkup} from 'react-dom/server'

const require=createRequire(import.meta.url)
function components(path){
  const built=buildSync({entryPoints:[fileURLToPath(new URL(path,import.meta.url))],
    bundle:true,write:false,platform:'node',packages:'external'})
  const module={exports:{}}
  new Function('require','module','exports',built.outputFiles[0].text)(require,module,module.exports)
  return module.exports
}
const {NativeTrials}=components('./native-trials.tsx')
const {CombinedCardList}=components('./combined.tsx')
const trial={candidate_id:'first-id',status:'measured',metric_id:'mae',rule_id:'constant_mean',
  seed:1,recipe:{estimator_id:'linear_regularized',objective:'mse',feature_cols:['height'],params:{alpha:1},preprocessing:{}},
  model_score:11,baseline_score:9,role_selected:true,number:1}
test('worse but explicitly selected candidate stays first; failure/duplicate are never scores',()=>{
  const rows=[trial,{...trial,candidate_id:'failed-id',status:'failed',technical_error:'candidate_fit_or_transform_failed',role_selected:false,number:2},
    {...trial,candidate_id:'later-id',model_score:2,role_selected:false,number:3},{...trial,status:'duplicate',role_selected:false,number:4}]
  const html=renderToStaticMarkup(createElement(NativeTrials,{rows}))
  assert.ok(html.indexOf('first-id')<html.indexOf('failed-id')&&html.indexOf('failed-id')<html.indexOf('later-id'))
  assert.equal(html.match(/동결하도록 선택한 후보/g)?.length,1)
  assert.match(html,/측정값이 없습니다/)
  assert.match(html,/재측정 없음/)
  assert.equal(html.match(/같은 폴드의 기준선/g)?.length,2)
  assert.match(html,/제출한 설계/)
})
test('native card is distinctly versioned, opt-in and explains who chooses the candidate',()=>{
  for(const source_kind of ['bundle','equivalence']){
    const html=renderToStaticMarkup(createElement(CombinedCardList,{kind:'native-loop',cards:[{handle:'a',name:'Invented',
      fixture_only:true,available:true,source_kind}],disabled:false,select:()=>{}}))
    assert.match(html,/반복 탐색 v2/)
    assert.match(html,/어떤 후보를 동결하거나 보고할지는 역할이 정합니다/)
    assert.match(html,/합성 검증용/)
  }
})

test('semantic rejection and metric rejection use finite descriptions without ID or invented scores',()=>{
  const rows=[{...trial,candidate_id:null,status:'failed',technical_error:'invalid_numeric_recipe',role_selected:false,number:1,
    recipe:{estimator_id:null,objective:null,feature_cols:[],params:{},preprocessing:{}}},
    {...trial,status:'failed',role_selected:false,technical_error:'candidate_metric_failed',number:2}]
  const html=renderToStaticMarkup(createElement(NativeTrials,{rows}))
  assert.match(html,/미부여/)
  assert.match(html,/제출한 설계가 승인된 기술 조건과 다릅니다/)
  assert.match(html,/점수를 계산하지 못했습니다/)
  assert.doesNotMatch(html,/모델 11/)
})
