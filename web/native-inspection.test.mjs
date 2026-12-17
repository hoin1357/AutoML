import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createRequire} from 'node:module'
import {fileURLToPath} from 'node:url'
import {buildSync} from 'esbuild'
import {createElement} from 'react'
import {renderToStaticMarkup} from 'react-dom/server'

const require = createRequire(import.meta.url)
function loadModule(name) {
  const result=buildSync({entryPoints:[fileURLToPath(new URL(name,import.meta.url))],
    bundle:true,write:false,platform:'node',packages:'external'})
  const module={exports:{}}
  new Function('require','module','exports',result.outputFiles[0].text)(require,module,module.exports)
  return module.exports
}
const {ProjectEntry,Composer}=loadModule('./controls.tsx')
const {importProfile}=loadModule('./folder.tsx')
const noop=()=>{}
const small={id:'draft',filename:'ordinary.csv',rows:3,columns:['id','값'],dates:[],ids:[],warnings:[]}
const checked={...small,filename:'observed.parquet',
  local_parquet_inspection:{status:'metadata_only',source_bytes:76922042}}
function render(profile, busy=false){
  const child=createElement(Composer,{text:'',change:noop,submit:noop,disabled:false,placeholder:'원하는 분석'},
    createElement('button',null,'연구 설정'))
  return renderToStaticMarkup(createElement(ProjectEntry,{profile,busy,replace:noop,remove:noop},child))
}

test('inspection-only entry shows metadata and never renders the research controls', ()=>{
  const html=render(checked)
  assert.match(html,/파일 확인만 완료/)
  assert.match(html,/파일의 크기와 형식만 확인했어요/)
  assert.match(html,/행 값은 읽지 않았고, 이 파일로 상담·연구·최종평가를 시작할 수 없어요/)
  assert.match(html,/observed\.parquet/)
  assert.match(html,/76,922,042 바이트/)
  assert.match(html,/파일에 기록된 행·열: 3행 · 2열/)
  assert.match(html,/첨부 삭제/)
  assert.match(html,/다른 파일 선택/)
  assert.doesNotMatch(html,/<textarea|aria-label="보내기"|연구 설정/)
  assert.equal(render(checked,true).match(/disabled=""/g)?.length,2)
})

test('ordinary and unattached drafts still render send, text and research controls', ()=>{
  for (const profile of [small,undefined]) {
    const html=render(profile)
    assert.match(html,/<textarea/)
    assert.match(html,/aria-label="보내기"/)
    assert.match(html,/연구 설정/)
    assert.doesNotMatch(html,/파일 확인만 완료/)
  }
})

test('completed metadata import never reports all row data read', async t=>{
  t.mock.method(globalThis,'fetch',async ()=>({ok:true,json:async ()=>checked}))
  globalThis.window={setTimeout,clearTimeout}
  t.after(()=>{delete globalThis.window})
  const progress=[]
  const profile=await importProfile('desktop/import',{ticket:'opaque',indices:[0]},p=>progress.push(p))
  assert.equal(profile,checked)
  assert.deepEqual(progress,[0,undefined])
})

test('distributed bundle contains the confirmed inspection-only labels', ()=>{
  const bundle=readFileSync(new URL('./public/app.js',import.meta.url),'utf8')
  assert.match(bundle,/큰 Parquet 확인만/)
  assert.match(bundle,/파일 확인만 완료/)
  assert.match(bundle,/이 파일로 상담·연구·최종평가를 시작할 수 없어요/)
  assert.match(bundle,/CSV, XLSX · 합계 70MB까지/)
})
