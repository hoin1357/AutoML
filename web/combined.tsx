import {useEffect,useRef,useState} from 'react'
import {LoaderCircle,Table2} from 'lucide-react'
import {api,effortName} from './api'
import {Modal} from './controls'
import type {ResearchMode,RecoveryCheckpointView} from './api'

export type CombinedSourceCard={
  handle:string,name:string,message:string,research_mode:ResearchMode,fixture_only:boolean,
  model:string,effort:string,max_calls:number,max_seconds:number,available:boolean,source_kind?:'bundle'|'equivalence',recovery_guarded?:boolean
}
type AdmissionStatus=RecoveryCheckpointView & {
  id:string,status:'planning'|'acquiring'|'staging'|'started'|'deferred'|'failed'|'cancelled'|'reported',
  reason:string|null,reason_message?:string,calls_consumed:number,cancel_requested:boolean,project_id:string|null
}
type SourceKind='combined'|'archive'|'equivalence'|'bundle'|'native-loop'
const loopScope='각 실험은 연구 역할이 제안하고, 앱은 같은 개발 폴드에서 모델과 기준선을 측정합니다. 어떤 후보를 동결하거나 보고할지는 역할이 정합니다.'
const bundleScope='사실표의 각 행에 같은 판본의 정적 참조표를 결합합니다. 보고서에서 동결 모델이 실제 선택한 참조표 특성을 확인하세요.'
const tupleScope='전체 예측 입력 튜플이 겹치지 않는 분할입니다. 개체·시간·통계적 독립성을 입증하지 않습니다.'
const archiveScope='기록된 같은 기간의 수치 관계를 회고적으로 검증합니다. 미래 예측이나 실시간 특성 이용 가능성을 확인하지 않습니다.'
const liveAdmission=(value?:AdmissionStatus)=>!!value&&['planning','acquiring','staging'].includes(value.status)
const statusText:Record<AdmissionStatus['status'],string>={
  planning:'공개 자료의 설명만으로 분할 계획을 검토하고 있어요.',
  acquiring:'평가자가 승인된 원본을 취득해 개발 자료와 최종평가 자료를 분리하고 있어요.',
  staging:'분리된 개발 자료로 작업을 준비하고 있어요.',
  started:'개발 자료 상담을 시작했어요.',
  deferred:'자료 설명만으로는 계획을 확정하지 못했어요. 원본을 취득하지 않았어요.',
  failed:'승인된 접수를 완료하지 못했어요. 이미 사용한 접수 권한은 다시 쓰지 않아요.',
  reported:'연구 역할이 추가 평가를 요청하지 않았어요.',
  cancelled:'접수를 중단했어요. 이미 사용한 접수 권한은 다시 쓰지 않아요.'
}
const checkpointLabels:Record<string,string>={
  source:'원본 취득 권한',intake_committed:'원본 취득 기록',
  confirmation:'확인 평가 권한',confirmation_committed:'확인 평가 기록',
  final:'최종 평가 권한',final_committed:'최종 평가 기록',
  completed:'보고서·새 입력 예측·재시작 확인 기록',closed:'접수 종료 기록'
}
export function RecoveryCheckpointStatus({view}:{view?:RecoveryCheckpointView}){
  if(view?.recovery_guarded!==true)return null
  const label=(phase?:string|null)=>phase&&Object.prototype.hasOwnProperty.call(checkpointLabels,phase)?checkpointLabels[phase]:null
  const wait=label(view.checkpoint_waiting_phase)
  const latest=label(view.checkpoint_phase)
  return <div role="status" className="well">
    {view.checkpoint_blocked===true?<p>독립 저장 확인이 불확실하여 중단했어요. 같은 권한을 다시 요청하지 않습니다.</p>:
      wait?<p>{wait}의 독립 저장 확인을 기다리고 있어요.</p>:
      <p>독립 저장 확인 뒤에만 원본 취득과 평가를 실행합니다.</p>}
    <small>마지막으로 확인된 독립 기록: {latest||'없음'}</small>
    {view.checkpoint_phase==='final_committed'&&<p>최종평가 기록은 확인되었습니다. 보고서, 실제 새 입력 예측과 재시작 검증은 별도로 확인해야 합니다.</p>}
  </div>
}
export function combinedStartBody(source:CombinedSourceCard){
  // No caller-selected split, locator, model or evaluator authority.
  return {name:source.name,message:source.message,research_mode:source.research_mode,consent:true}
}
export function CombinedCardList({cards,disabled,select,kind='combined'}:{cards:CombinedSourceCard[],disabled:boolean,select:(c:CombinedSourceCard)=>void,kind?:SourceKind}){
  return <div className="combined-entry">
    <h3><Table2 aria-hidden/>{kind==='native-loop'?'승인된 반복 탐색 연구':kind==='bundle'?'승인된 정적 참조표 결합 연구':kind==='equivalence'?'승인된 예측 입력 튜플 연구':kind==='archive'?'승인된 회고적 시계열 원본':'승인된 공개 원본에서 시작'}</h3>
    <p>{kind==='native-loop'?loopScope:kind==='bundle'?bundleScope:kind==='equivalence'?tupleScope:kind==='archive'?archiveScope:'전체 원본은 평가자만 취득해 개발 자료와 독립평가 자료로 분리합니다.'}</p>
    {cards.map(card=><div className="combined-card" key={card.handle}>
      <div><strong>{card.name}</strong>{kind==='native-loop'&&<small>{card.source_kind==='bundle'?'정적 참조표 결합':'전체 입력 튜플 분리'} · 반복 탐색 v2</small>}<small>{card.fixture_only?'합성 검증용 · 실제 데이터 아님':'승인된 원본'}</small>{card.recovery_guarded===true&&<small>복구 세대 · 독립 저장 확인 필수</small>}</div>
      <button type="button" className="soft" disabled={disabled||!card.available} onClick={()=>select(card)}>
        {card.available?'연구 범위 확인':'접수 권한 사용됨'}
      </button>
    </div>)}
  </div>
}

// The authenticated app projects finite Korean diagnostics. Never render
// the raw journal reason, evaluator exception, or role's free-form text.
export function AdmissionReason({admission}:{admission?:Pick<AdmissionStatus,'status'|'reason_message'>}){
  return admission?.status==='failed'&&admission.reason_message?
    <p role="status">{admission.reason_message}</p>:null
}

export function CombinedEntry({disabled,onProject,kind='combined'}:{disabled:boolean,onProject:(id:string)=>void,kind?:SourceKind}){
  const storageKey='studio-'+kind+'-admission'
  const sourceRoute=kind+'-sources',admissionRoute=kind+'-admissions/'
  const [cards,setCards]=useState<CombinedSourceCard[]>([])
  const [enabled,setEnabled]=useState(false)
  const [selected,setSelected]=useState<CombinedSourceCard>()
  const [consent,setConsent]=useState(false)
  const [busy,setBusy]=useState(false)
  const [failure,setFailure]=useState('')
  const [admission,setAdmission]=useState<AdmissionStatus>()
  const [admissionId,setAdmissionId]=useState('')
  const onProjectRef=useRef(onProject)
  onProjectRef.current=onProject
  async function refresh(){
    try{
      const value=await api<{enabled:boolean,sources:CombinedSourceCard[]}>(sourceRoute)
      setEnabled(value.enabled===true)
      setCards(value.enabled&&Array.isArray(value.sources)?value.sources:[])
    }catch{setEnabled(false);setCards([])}
  }
  useEffect(()=>{
    refresh()
    const saved=sessionStorage.getItem(storageKey)
    if(saved&&/^[a-f0-9]{32}$/.test(saved))setAdmissionId(saved)
  },[])
  useEffect(()=>{
    if(!admissionId)return
    let stopped=false,timer:ReturnType<typeof setTimeout>,failures=0
    async function poll(){
      try{
        const value=await api<AdmissionStatus>(admissionRoute+admissionId)
        if(stopped)return
        failures=0;setFailure('');setAdmission(value)
        if((value.status==='started'||((kind==='bundle'||kind==='native-loop')&&value.status==='reported'))&&value.project_id&&/^[a-f0-9]{32}$/.test(value.project_id)){
          sessionStorage.removeItem(storageKey);setAdmissionId('');onProjectRef.current(value.project_id);return
        }
        if(liveAdmission(value))timer=setTimeout(poll,700)
        else{sessionStorage.removeItem(storageKey);setAdmissionId('');refresh()}
      }catch{
        if(stopped)return
        failures++
        setFailure(failures<5?'새 접수를 만들지 않고 현재 접수의 상태를 확인하고 있어요.':
          '접수 상태를 확인하려면 창을 다시 열어 주세요. 새 접수를 요청하지 않아요.')
        if(failures<5)timer=setTimeout(poll,2000)
      }
    }
    poll()
    return ()=>{stopped=true;clearTimeout(timer)}
  },[admissionId])
  async function start(){
    if(!selected||!selected.available||!consent||busy||admissionId)return
    setBusy(true);setFailure('')
    try{
      const value=await api<AdmissionStatus>(sourceRoute+'/'+selected.handle+'/start',combinedStartBody(selected))
      if(!/^[a-f0-9]{32}$/.test(value.id))throw Error('접수 상태를 확인할 수 없어요.')
      sessionStorage.setItem(storageKey,value.id)
      setAdmission(value);setAdmissionId(value.id);setSelected(undefined);setConsent(false)
    }catch(e){
      setFailure(e instanceof Error?e.message:'접수 상태를 확인할 수 없어요.')
      // An uncertain send is not automatically replayed. Re-read cards
      // and require an independently remaining approval before another start.
      refresh()
    }finally{setBusy(false)}
  }
  async function cancel(){
    if(!admissionId||busy)return
    setBusy(true)
    try{
      const value=await api<AdmissionStatus>(admissionRoute+admissionId+'/cancel',{})
      setAdmission(value)
    }catch(e){setFailure(e instanceof Error?e.message:'접수 상태를 확인할 수 없어요.')}
    finally{setBusy(false)}
  }
  if(!enabled&&!admissionId&&!admission)return null
  if(!cards.length&&!admissionId&&!admission)return null
  return <>
    {!!cards.length&&<CombinedCardList kind={kind} cards={cards} disabled={disabled||busy||!!admissionId}
      select={card=>{setSelected(card);setConsent(false);setFailure('')}}/>}
    {(admission||admissionId)&&<section className="well combined-progress" aria-live="polite">
      <strong>{admission&&((kind==='bundle'||kind==='equivalence'||kind==='native-loop')&&admission.status==='deferred'?'연구 역할이 보류했습니다. 사용한 접수는 다시 열지 않습니다.':(kind==='bundle'||kind==='equivalence'||kind==='native-loop')&&admission.status==='staging'?'같은 동결 계획 안에서 상담·연구·검증을 진행하고 있어요.':statusText[admission.status])||'승인된 접수 상태를 확인하고 있어요.'}</strong>
      <AdmissionReason admission={admission}/><RecoveryCheckpointStatus view={admission}/>
      {!!admissionId&&<div className="row wrap"><LoaderCircle className="spin"/>
        <button type="button" className="soft" disabled={busy||!!admission?.cancel_requested} onClick={cancel}>
          {admission?.cancel_requested?'중단 요청됨':'접수 중단'}
        </button></div>}
      {admission&&<small>계획 요청 {admission.calls_consumed}회 · 제공자 사용량 미확정</small>}
    </section>}
    {failure&&!selected&&<p role="alert" className="combined-progress">{failure}</p>}
    {selected&&<Modal title="승인된 분석 범위를 확인하세요" close={()=>{if(!busy)setSelected(undefined)}}>
      <div className="prose"><strong>{selected.name}</strong><p>{selected.message}</p>
        <small>{selected.model} · {effortName(selected.effort)} · 최대 {selected.max_calls}회 / {Math.floor(selected.max_seconds/60)}분</small>
        {selected.fixture_only&&<p>이 카드는 합성 검증용입니다. 실제 데이터 평가로 집계되지 않아요.</p>}
      </div>
      {selected.recovery_guarded===true&&<p className="well">독립 저장소가 각 단계의 시작 권한을 확인하지 못하면 진행하지 않아요. 불확실한 권한은 다시 쓰지 않습니다.</p>}
      {kind!=='combined'&&<p className="well">{kind==='native-loop'?loopScope:kind==='bundle'?bundleScope:kind==='equivalence'?tupleScope:archiveScope}</p>}
      {kind==='native-loop'&&<p>{selected.source_kind==='bundle'?bundleScope:tupleScope}</p>}
      <p>앱은 자료 설명으로 먼저 계획을 확정합니다. 전체 원본은 평가자만 취득하며 독립평가용 자료는 모델 설계 역할에 보내지 않아요.</p>
      <label className="row"><input type="checkbox" checked={consent} disabled={busy} onChange={e=>setConsent(e.target.checked)}/>
        표시된 연구 범위로 접수하는 데 동의합니다.</label>
      {failure&&<p role="alert">{failure}</p>}
      <div className="buttons"><button type="button" className="plain" disabled={busy} onClick={()=>setSelected(undefined)}>취소</button>
        <button type="button" className="primary" disabled={!consent||busy||!selected.available} onClick={start}>
          {busy?'접수 중…':'승인된 원본 연구 시작'}
        </button></div>
    </Modal>}
  </>
}
