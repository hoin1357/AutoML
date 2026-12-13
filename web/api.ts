export type Connection = {provider:string, model:string, effort:string, ready:boolean, saved:boolean, has_key:boolean, codex:boolean, note:string}
export type Desktop = {enabled:boolean,cpu_threads:number,ram_gb:number,gpu:string|null}
export type Selection = {ticket:string,entries:{name:string,folder:string,size:number}[]}
export type Profile = {id:string,filename:string,files?:string[],rows:number,columns:string[],dates:string[],ids:string[],warnings:string[],large?:boolean}
export type LargeOptions = {target:string,task:'regression'|'binary',features:string[],mode:string,origin:string,group:string,advice:boolean}
export type Options = {mode:string,id:string,group:string,origin:string,settled:string,lag:number|null}
export const researchModes={
  guided:{name:'단계별 연구',hint:'분야별 가설을 검토하고, 모델 결합이나 확률 보정이 도움이 되는지 살펴봐요.'},
  team:{name:'세 관점 비교',hint:'도메인·통계·머신러닝 관점에서 따로 제안한 방법을 비교해요. 전체 예산을 함께 사용해요.'},
  legacy:{name:'기존 자율 연구',hint:'한 연구자가 실험 순서와 검토할 방법을 스스로 정해요.'}
}
export type ResearchMode = keyof typeof researchModes
export type Summary = {id:string, name:string, created:number, status:string}
type Result = {primary_metric?:string, score?:number, baseline_score?:number}
type Stage = {status:string, turns?:number, screen_attempts?:number, candidate_attempts?:number}
export type Project = Summary & {
  large?:boolean, stage_message?:string, advice?:string,
  large_result?:{score:number,baseline_score:number,metric:string,device:string,train_rows:number,holdout_rows:number,model:string,target:string},
  research_mode?:ResearchMode,
  cost?:number, experiments?:{number:number, family:string, metric:string, score:number,qualified:boolean,selected:boolean}[],
  profile:Profile, message:string, filename:string, model:string, provider:string, max_tokens:number, max_seconds:number,
  started?:number, ended?:number, tokens:number, error?:string, offer:boolean, turn:number,
  messages:{role:string,text:string}[], progress:{status?:string,researching?:boolean,stages?:Record<string,Stage>,holdout?:Result,deployment_recommendation?:string},
  report:boolean,can_predict:boolean,predictions:{id:string,created:number}[]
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
export const live=(j:Summary)=>j.status==='running'||j.status==='waiting'
export const sample='새 매물의 거래 가격을 예상하고 싶어요. 품질 등급, 건축 연도, 거주 면적, 차고와 지하실 정보는 매물을 처음 볼 때 알고 있어요. 과거 가격의 평균이나 중앙값 중 더 잘 맞는 방식에 비해 오차가 평균 몇 달러 줄어드는지 알려주세요.'
export const modes=[{name:'빠른 연구',tokens:300000,mins:30},{name:'표준 연구',tokens:600000,mins:180},{name:'심층 연구',tokens:1000000,mins:1440}]
export const stageNames:Record<string,string>={
  reserve_data:'평가 자료 분리',intake:'상담 및 데이터 이해',build_package:'분석 자료 구성',
  design_splits:'검증 기준 확정',search_eda:'데이터 탐색',design_run:'모델 학습과 비교',
  holdout:'최종 독립 평가',customer_report:'보고서 작성'
}
export const outcomes:Record<string,string>={
  declined:'제안을 거절해 상담을 마쳤어요.',blocked_needs_data:'문제를 해결하려면 추가 자료가 필요해요.',
  rule_first:'먼저 적용해 볼 수 있는 규칙을 제안했어요.', confirmation_failed:'별도 검증을 통과하지 못해 사용을 보류했어요.',
  evaluation_criteria_unresolved:'합의한 평가 조건을 적용할 수 없었어요.',needs_enrichment:'자료를 보강한 후 다시 검토하세요.',
  token_budget_exhausted:'토큰 한도에 도달해 연구를 마쳤어요.',runtime_exhausted:'연구 시간 한도에 도달했어요.',
  deploy_ml:'예측 모델이 독립 평가를 통과했어요.',deploy_rule:'검증을 통과한 규칙을 사용할 수 있어요.',
  no_qualified_candidate:'검증을 통과한 후보가 없어요.',hold_needs_data_or_enrichment:'검증 결과에 따라 사용을 보류했어요.'
}
