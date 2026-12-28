export type Connection = {
  provider:string, model:string, effort:string, ready:boolean, saved:boolean, has_key:boolean, codex:boolean, note:string,
  codex_selection:string, codex_model:string, codex_effort:string, codex_effort_selection:string, api_model:string, api_effort:string
}
export const modelName=(model:string)=>model==='codex-default'?'Codex 기본 모델':model
const effortLabels:Record<string,string>={
  none:'추론 끄기',minimal:'최소',low:'낮음',medium:'보통',high:'높음',xhigh:'매우 높음',
  max:'최대',ultra:'울트라',persistent:'장시간 추론'
}
export const effortName=(value:string)=>value?effortLabels[value]||value:'자동'
export type Desktop = {enabled:boolean,cpu_threads:number,ram_gb:number,gpu:string|null}
export type Selection = {ticket:string,entries:{name:string,folder:string,size:number}[]}
export type TableProfile = {rows:number,columns:string[],dates:string[],ids:string[],warnings:string[]}
export type Profile = TableProfile & {
  id:string,filename:string,files?:string[],tables?:TableProfile[],
  local_parquet_inspection?:{status:'metadata_only',source_bytes:number}
}
export const researchModes={
  guided:{name:'단계별 연구',when:'처음 분석하거나 기준이 필요할 때',hint:'AI가 근거를 보고 다음 실험이나 마무리를 제안해요. 앱은 합의한 검증 기준을 지켜요.'},
  team:{name:'세 관점 검토',when:'여러 요인이 얽혀 방법을 고르기 어려울 때',hint:'한 연구 기록을 공유하면서 현장·통계·머신러닝 관점을 차례로 검토해요.'},
  legacy:{name:'기존 자율 연구',when:'이전 자율 연구와 결과를 비교할 때',hint:'AI가 실험 방법과 순서를 제안해요. 사전에 합의한 평가 조건은 바꾸지 않아요.'}
}
export type ResearchMode = keyof typeof researchModes
export type Summary = {id:string, name:string, created:number, status:string}
type Result = {status?:string, primary_metric?:string, score?:number, baseline_score?:number}
type Stage = {status:string, evaluation_status?:string, turns?:number, screen_attempts?:number, candidate_attempts?:number}
export type AssessmentCard = {generation:string,turn:number,card_sha256:string,kind:'scope_offer'|'question',text:string}
export type NativeTrial = {
  number:number,candidate_id:string|null,status:'measured'|'failed'|'duplicate',technical_error:string|null,
  metric_id:string,rule_id:string,model_score:number|null,baseline_score:number|null,role_selected:boolean,
  feature_origins?:{feature:string,source:'fact'|'lookup',member:string,column:string}[],
  seed:number,recipe:{estimator_id:string|null,objective:string|null,feature_cols:string[],params:Record<string,unknown>,preprocessing:unknown}
}
export type RecoveryCheckpointView = {
  recovery_guarded?:boolean,checkpoint_phase?:string|null,
  checkpoint_waiting_phase?:string|null,checkpoint_blocked?:boolean
}
export type Project = Summary & RecoveryCheckpointView & {
  native_loop_version?:string,native_experiments?:NativeTrial[],

  study_mode?:string, assessment_status?:string, development_report_verified?:boolean, development_action?:DevelopmentAction,
  assessment_source_kind?:'combined-source-derived'|'separate-publisher-holdout'|'temporal-publisher-separated'|'retrospective-archive-derived'|'full-predictor-equivalence'|'static-lookup-bundle', retained_reference_available?:boolean,lookup_feature_selected?:boolean,selected_features?:{feature:string,source:'fact'|'lookup',member:string,column:string}[], claim_scope?:'retrospective_same_period_archive'|'unseen_full_predictor_tuples_only'|'static_bundle_unseen_full_predictor_tuples_only', assessment_source_rows?:{full:number,development:number,outer_holdout:number},
  assessment_mode?:boolean, assessment_card?:AssessmentCard|null, assessment_verified?:boolean, fixture_only?:boolean, synthetic?:boolean, official_evaluation?:boolean, fixture_prediction_available?:boolean, assessment_prediction_available?:boolean, assessment_result?:{metric_id:string,rows:number,score:number,baseline_score?:number|null,passed:boolean|null}, report_formats?:string[],
  // Only projects created by the previous local XGBoost workflow use these fields.
  large?:boolean, stage_message?:string, advice?:string,
  large_result?:{score:number,baseline_score:number,metric:string,device:string,train_rows:number,holdout_rows:number,model:string,target:string},
  research_mode?:ResearchMode,
  public_research?:boolean, public_research_summary?:{status:string,papers:number,joined:number,blocked:number}|null,
  llm_in_flight?:boolean, usage_missing?:boolean,
  cost?:number, experiments?:{number:number, family:string, metric:string, score:number,qualified:boolean,selected:boolean,incomplete_check?:boolean,development_measured?:boolean,measurement_kind?:'model'|'baseline',training_objective?:'mse'|'mae'|'logloss',feature_count?:number,parameters?:Record<string,number>}[],
  profile:Profile, message:string, filename:string, model:string, provider:string, effort?:string, max_tokens:number|null, max_seconds:number|null,
  source_profile?:Profile, selected_indices?:number[], reviewing?:boolean,
  review?:{roles?:string[]}|null,
  coverage?:{rows:number,columns:number,missing:{name:string,rate:number}[]}|null,
  started?:number, ended?:number, waiting_since?:number, waited_seconds?:number, tokens:number, error?:string, offer:boolean, turn:number, recoveries?:number,
  messages:{role:string,text:string}[], progress:{llm_usage?:{total?:{unknown_usage_calls?:number}},status?:string,researching?:boolean,rechecking?:boolean,stages?:Record<string,Stage>,holdout?:Result,deployment_recommendation?:string},
  report:boolean,can_predict:boolean,can_resume?:boolean,resume_research?:boolean,resume_design?:boolean,can_skip_comparisons?:boolean,
  can_review_prediction?:boolean,can_forecast?:boolean,reference_only?:boolean,prediction_guidance?:string|null,
  predictions:{id:string,created:number}[]
}

// Send back only the exact server-displayed assessment card identity. The
// browser never generates assessment authority or infers assent.
export function consultationReply(job:Pick<Project,'assessment_mode'|'assessment_card'|'status'|'turn'|'offer'|'messages'>,text:string){
  if(job.status!=='waiting'||!text.trim())return null
  if(!job.assessment_mode)return {text,turn:job.turn}
  const card=job.assessment_card,last=job.messages[job.messages.length-1]
  if(!card||card.turn!==job.turn||!Number.isSafeInteger(card.turn)
      ||!(/^[a-f0-9]{32}$/).test(card.generation)||!(/^[a-f0-9]{64}$/).test(card.card_sha256)
      ||!['scope_offer','question'].includes(card.kind)||job.offer!==(card.kind==='scope_offer')
      ||last?.role!=='assistant'||last.text!==card.text)return null
  return {text,turn:card.turn,generation:card.generation,card_sha256:card.card_sha256}
}

export async function api<T>(path:string, data?:unknown, launch?:string):Promise<T>{
  const form = data instanceof FormData
  const response=await fetch('/api/'+path,{
    method:data!==undefined?'POST':'GET',
    body:form?data:JSON.stringify(data),
    headers:{'X-Studio':'1',...(!form?{'Content-Type':'application/json'}:{}),...(launch?{'X-Launch':launch}:{})}
  })
  const value=await response.json().catch(()=>null)
  if(!response.ok) throw Error(value?.detail||'작업을 처리하지 못했습니다. 실행 창을 확인해 주세요.')
  return value
}
export function upload(...files:File[]){
  const body=new FormData()
  for(const file of files)body.append('file',file,file.name)
  return body
}
export const nice=(value:number)=>value.toLocaleString('ko-KR',{maximumFractionDigits:Math.abs(value)<1?5:2})
export const live=(j:Pick<Summary,'status'>)=>j.status==='running'||j.status==='recovering'||j.status==='waiting'
export function usageNote(job:Project){
  if(job.assessment_mode)return 'Dot 중계의 실제 제공자 사용량은 미확정이에요.'
  if(job.usage_missing||job.progress.llm_usage?.total?.unknown_usage_calls||(job.llm_in_flight&&!live(job)))
    return '사용량을 확인하지 못한 요청이 있어요. 최종 합계는 미확정이에요.'
  return job.llm_in_flight?'현재 요청은 응답 후에 반영돼요.':''
}
// Test provenance is explicit. A missing or future provider identifier is
// not evidence of a verified account or measured token usage.
export const isAssistedProject=(job:Pick<Project,'provider'>)=>job.provider==='agent-assisted-replay'
export function providerLabel(provider:string){
  if(provider==='openai')return 'OpenAI API'
  if(provider==='codex-cli')return 'Codex CLI'
  if(provider==='dot-assessment-research-mailbox'||provider==='dot-archive-research-mailbox'||provider==='dot-temporal-research-mailbox')return 'Dot 연구 중계 · 제공자 및 사용량 미확인'
  if(provider==='dot-dev-mailbox')return 'Dot DEV 중계 · 제공자 및 사용량 미확인'
  if(provider==='agent-assisted-replay')return '보조 검증 · 실제 제공자 호출 없음'
  return '연결 방식 미확인'
}
export function evaluationGateNote(job:Pick<Project,'progress'|'status'|'can_predict'|'can_review_prediction'>){
  // Give the holdout claim only when the app recorded that no evaluation was run.
  if(live(job)||job.can_predict||job.can_review_prediction)return ''
  if(job.progress.holdout?.status!=='skipped'&&job.progress.stages?.holdout?.evaluation_status!=='skipped')return ''
  if(job.progress.status==='holdout_deferred')
    return '최종 독립 평가는 진행하지 않았고 새 예측도 제공하지 않았어요.'
  if(job.progress.status==='confirmation_failed')
    return '확인 검증을 통과하지 못해 최종 독립 평가는 하지 않았고 새 예측도 제공하지 않았어요.'
  if(job.progress.stages?.study_decision?.status==='completed'&&job.progress.status!=='search_only')
    return '검토는 끝났지만 최종 독립 평가는 하지 않았어요. 예측을 보류한 이유는 보고서에서 확인하세요.'
  return ''
}
export const sample='이 자료로 어떤 일을 개선할 수 있을까요? 실제로 확인할 수 있는 결과를 기준으로 추천해 주세요.'
export const modes=[{name:'시간 제한 없음',mins:null},{name:'빠른 연구',mins:30},{name:'표준 연구',mins:180},{name:'심층 연구',mins:1440}]
export const stageNames:Record<string,string>={
  reserve_data:'평가 자료 분리',intake:'상담 및 데이터 이해',build_package:'분석 자료 구성',
  design_splits:'검증 기준 확정',search_eda:'데이터 탐색',design_run:'모델 학습과 비교',
  study_decision:'확인 결과 검토',
  pre_holdout_decision:'최종 평가 여부 검토',
  holdout:'최종 독립 평가',customer_report:'보고서 작성'
}
export const outcomes:Record<string,string>={
  grouped_preview_only:'복합 단위 미리보기만 마쳤어요. 학습이나 독립평가는 진행하지 않았어요.',
  declined:'제안을 거절해 상담을 마쳤어요.',blocked_needs_data:'문제를 해결하려면 추가 자료가 필요해요.',
  rule_first:'먼저 적용해 볼 수 있는 규칙을 제안했어요.', confirmation_failed:'별도 검증을 통과하지 못해 사용을 보류했어요.',
  evaluation_criteria_unresolved:'합의한 평가 조건을 적용할 수 없었어요.',needs_enrichment:'자료를 보강한 후 다시 검토하세요.',
  token_budget_exhausted:'남은 토큰으로 검증을 마치기 어려워 적용을 보류했어요.',runtime_exhausted:'작업 시간 안에 검증을 마치지 못해 적용을 보류했어요.',
  failed:'연구가 멈춘 이유와 진행 내역을 확인하세요.',
  search_only:'개발 자료에서 모델 비교를 마쳤어요. 최종 독립 평가는 진행하지 않았어요.',
  transport_failed:'AI 연결이 끊겨 연구를 멈췄어요.',
  confirmation_interrupted:'후보 확인 검증이 중단됐어요.',
  holdout_deferred:'최종 독립 평가 없이 연구를 마쳤어요.',
  deploy_ml:'예측 모델이 독립 평가를 통과했어요.',deploy_rule:'검증을 통과한 규칙을 사용할 수 있어요.',
  pending_operations:'독립 평가를 통과했어요. 업무에 적용하기 전 보고서의 확인 사항을 점검하세요.',
  no_qualified_candidate:'검증을 통과한 후보가 없어요.',hold_needs_data_or_enrichment:'검증 결과에 따라 사용을 보류했어요.'
}

// A WebView may close its stream permanently on network error. Re-read the
// authoritative snapshot before reconnecting, including terminal events missed
// while offline. Never reopen a disposed project or replay a POST.
export function watchProject(id:string,show:(data:Project)=>void,offline:(lost:boolean)=>void){
  const path='projects/'+id
  let stream:EventSource|undefined
  let timer:ReturnType<typeof setTimeout>|undefined
  let closed=false
  let delay=1000
  function close(){
    closed=true
    clearTimeout(timer)
    stream?.close()
  }
  function publish(data:Project){
    if(closed||data.id!==id)return false
    offline(false)
    show(data)
    if(!live(data))close()
    return !closed
  }
  function reconnect(){
    if(closed||timer!==undefined)return
    stream?.close()
    stream=undefined
    offline(true)
    timer=setTimeout(async()=>{
      timer=undefined
      if(closed)return
      try{
        const data=await api<Project>(path)
        if(data.id!==id)throw Error()
        if(publish(data))connect()
      }catch{
        reconnect()
      }
    },delay)
    delay=Math.min(15000,delay*2)
  }
  function connect(){
    if(closed)return
    const events=new EventSource('/api/'+path+'/events')
    stream=events
    events.onmessage=e=>{
      if(stream!==events||closed)return
      try{
        const data:Project=JSON.parse(e.data)
        if(data.id!==id)throw Error()
        delay=1000
        publish(data)
      }catch{reconnect()}
    }
    events.onerror=()=>{if(stream===events)reconnect()}
  }
  connect()
  return close
}
export type DevelopmentAction = 'report'|'hold'|'separate_study'|'report_dev_results'
export const developmentDecision:Record<DevelopmentAction,string> = {
  report:'연구 역할이 개발 자료에서 측정한 결과만 보고하기로 했어요.',
  hold:'연구 역할이 모델 동결과 다음 평가를 보류했어요.',
  report_dev_results:'연구 역할이 후보를 동결하지 않고 개발 자료에서 측정한 결과만 보고했어요.',
  separate_study:'연구 역할이 이번 후보를 동결하지 않고 별도 연구를 권했어요.'
}
