import test from 'node:test'
import assert from 'node:assert/strict'
import {consultationReply, evaluationGateNote, isAssistedProject, live, outcomes, providerLabel, stageNames, usageNote, watchProject} from './api.ts'

test('role-assisted proof is not labelled a live Codex provider', ()=>{
  assert.equal(isAssistedProject({provider:'agent-assisted-replay'}),true)
  assert.equal(isAssistedProject({provider:'codex-cli'}),false)
  assert.match(providerLabel('agent-assisted-replay'),/실제 제공자 호출 없음/)
  assert.equal(providerLabel('future-unknown'),'연결 방식 미확인')
  assert.equal(stageNames.study_decision,'확인 결과 검토')
})

test('only app-confirmed skipped holdout allows the no-evaluation badge', ()=>{
  const held={status:'completed', can_predict:false, can_review_prediction:false,
    progress:{status:'confirmation_failed', holdout:{status:'skipped'}, stages:{study_decision:{status:'completed'}}}}
  assert.match(evaluationGateNote(held),/최종 독립 평가는 하지 않았고/)
  assert.equal(evaluationGateNote({...held, status:'running'}),'')
  assert.equal(evaluationGateNote({...held, can_predict:true}),'')
  assert.equal(evaluationGateNote({...held, progress:{status:'confirmation_failed'}}),'')
  assert.equal(evaluationGateNote({...held, progress:{...held.progress, holdout:{status:'OFFICIAL_HOLDOUT_SCORED'}}}),'')
})

function setup(t) {
  const streams=[], states=[], alerts=[], reads=[]
  const original=globalThis.EventSource
  globalThis.EventSource=class {
    constructor(url){assert.equal(url, '/api/projects/a/events');streams.push(this)}
    send(status){this.onmessage({data:JSON.stringify({id:'a',status})})}
    close(){this.closed=true}
  }
  t.after(()=>{globalThis.EventSource=original})
  t.mock.timers.enable({apis:['setTimeout']})
  t.mock.method(globalThis,'fetch',async (url,opts)=>{
    assert.equal(url,'/api/projects/a')
    assert.equal(opts.method,'GET')
    const read=reads.shift(); return {ok:true,json:async()=>read()}
  })
  const stop=watchProject('a',job=>states.push(job.status),lost=>alerts.push(lost))
  t.after(stop)
  return {streams,states,alerts,reads,stop}
}

test('recovery is live for arbitrarily long waits; search-only does not promise independent validation', t=>{
  const {streams,states}=setup(t)
  assert.equal(live({status:'recovering'}),true)
  assert.equal(live({status:'completed'}),false)
  assert.match(outcomes.search_only,/최종 독립 평가는 진행하지 않았어요/)
  streams[0].send('recovering')
  t.mock.timers.tick(16000)
  assert.ok(!streams[0].closed)
  streams[0].send('running')
  streams[0].send('completed')
  assert.deepEqual(states,['recovering','running','completed'])
  assert.ok(streams[0].closed)
})

test('lost stream closes, retries GET with backoff, restores a running job and observes its end', async t=>{
  const {streams,states,alerts,reads}=setup(t)
  reads.push(()=>{throw Error('offline')},()=>({id:'a',status:'recovering'}))
  streams[0].onerror()
  streams[0].onerror()
  assert.ok(streams[0].closed)
  assert.deepEqual(alerts,[true])
  t.mock.timers.tick(1000)
  await new Promise(setImmediate)
  t.mock.timers.tick(2000)
  await new Promise(setImmediate)
  assert.deepEqual(alerts,[true,true,false])
  assert.equal(streams.length,2)
  streams[0].send('failed')
  streams[1].send('completed')
  assert.deepEqual(states,['recovering','completed'])
  assert.ok(streams[1].closed)
})

test('terminal snapshot received after loss does not open another stream', async t=>{
  const {streams,states,reads}=setup(t)
  reads.push(()=>({id:'a',status:'completed'}))
  streams[0].onerror()
  t.mock.timers.tick(1000)
  await new Promise(setImmediate)
  assert.deepEqual(states,['completed'])
  assert.equal(streams.length,1)
})

test('leaving the project while a read is pending discards its late result',async t=>{
  const {streams,states,reads,stop}=setup(t)
  const {promise,resolve}=Promise.withResolvers()
  reads.push(()=>promise)
  streams[0].onerror()
  t.mock.timers.tick(1000)
  await new Promise(setImmediate)
  stop()
  resolve({id:'a',status:'running'})
  await new Promise(setImmediate)
  assert.deepEqual(states,[])
  assert.equal(streams.length,1)
})

test('known tokens are not displayed as a complete total during a call or after lost usage',()=>{
  const job={status:'running',progress:{}}
  assert.equal(usageNote(job),'')
  assert.match(usageNote({...job,llm_in_flight:true}),/응답 후/)
  assert.match(usageNote({...job,status:'cancelled',llm_in_flight:true}),/미확정/)
  assert.match(usageNote({...job,usage_missing:true}),/미확정/)
  assert.match(usageNote({...job,progress:{llm_usage:{total:{unknown_usage_calls:1}}}}),/미확정/)
})


test('assessment consultation replies bind only the exact currently displayed card',()=>{
  const normal={status:'waiting',turn:2,offer:false,messages:[{role:'assistant',text:'질문'}]}
  assert.deepEqual(consultationReply(normal,'답'),{turn:2,text:'답'})
  const card={generation:'a'.repeat(32),turn:2,card_sha256:'b'.repeat(64),kind:'question',text:'질문'}
  const job={...normal,assessment_mode:true,assessment_card:card}
  assert.deepEqual(consultationReply(job,'답'),{turn:2,text:'답',generation:card.generation,card_sha256:card.card_sha256})
  assert.equal(consultationReply({...job,assessment_card:null},'답'),null)
  assert.equal(consultationReply({...job,turn:3},'답'),null)
  assert.equal(consultationReply({...job,messages:[{role:'assistant',text:'다른 질문'}]},'답'),null)
  assert.equal(consultationReply({...job,status:'running'},'답'),null)
  assert.equal(consultationReply({...job,offer:true},'답'),null)
  assert.equal(consultationReply({...job,assessment_card:{...card,generation:'bad'}},'답'),null)
  assert.match(usageNote(job),/미확정/)
  assert.match(providerLabel('dot-assessment-research-mailbox'),/미확인/)
})
