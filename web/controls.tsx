import {useEffect, useRef, useState, type ReactNode} from 'react'
import {ArrowUp, Check, ChevronDown, Eye, EyeOff, FileSpreadsheet, LoaderCircle, Paperclip, RefreshCw, SlidersHorizontal, X} from 'lucide-react'
import {api,effortName,modelName,modes,nice,researchModes,type Connection,type Profile,type ResearchMode} from './api'

export function Modal({title,close,children}:{title:string,close:()=>void,children:ReactNode}){
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{ref.current?.showModal()},[])
  return <dialog ref={ref} onCancel={e=>{e.preventDefault();close()}} aria-label={title}>
    <div className="modalhead"><h2>{title}</h2><button className="icon" onClick={close} aria-label="닫기"><X/></button></div>
    {children}
  </dialog>
}

type ModelList={models:{id:string,name:string,efforts:string[],default_effort?:string}[],default:string,profile_effort?:string,note:string}

export function Settings({conn,close,update}:{conn:Connection,close:()=>void,update:(c:Connection)=>void}){
  const [fields,set]=useState({
    provider:!conn.ready&&!conn.has_key&&conn.codex?'codex-cli':conn.provider,
    api:conn.api_model,codex:conn.codex_selection,apiEffort:conn.api_effort,codexEffort:conn.codex_effort_selection||'',key:'',save:conn.saved
  })
  const [catalog,loaded]=useState<ModelList>()
  const [version,refresh]=useState(0)
  const [show,reveal]=useState(false)
  const [error,fail]=useState('')
  const [busy,wait]=useState(false)
  const {provider,save}=fields
  const openai=provider==='openai'
  const key=openai?fields.key.trim():''
  const canLoad=openai?!!key||conn.has_key:conn.codex
  const loading=canLoad&&!catalog
  const models=catalog?.models??[]
  const selected=models.find(m=>m.id===(openai?fields.api||catalog?.default:fields.codex))
  const model=selected?.id||(openai?'':'codex-default')
  const resolved=selected??models.find(m=>m.id===catalog?.default)
  const efforts=openai?['low','medium','high','xhigh']:resolved?.efforts??[]
  const chosen=openai?fields.apiEffort:fields.codexEffort
  const effort=efforts.includes(chosen)?chosen:''
  const automatic=!openai&&(efforts.includes(catalog?.profile_effort||'')?catalog?.profile_effort:resolved?.default_effort)
  const canSubmit=!busy&&canLoad&&!loading&&!!model
  useEffect(()=>{
    loaded(undefined)
    fail('')
    if(!canLoad)return
    let active=true
    const timer=setTimeout(async()=>{
      try{
        const list=await api<ModelList>('models',openai?{provider,key}:{provider})
        if(active)loaded(list)
      }catch(e){
        if(!active)return
        loaded({models:[],default:'',note:''})
        fail((e as Error).message)
      }
    },key?600:0)
    return ()=>{active=false;clearTimeout(timer)}
  },[provider,key,canLoad,version])
  async function submit(clear=false){
    if(busy||(!clear&&!canSubmit))return
    wait(true);fail('')
    const payload=openai?{provider,model,key,effort,save}:{provider,model,effort}
    try{update(await api<Connection>(clear?'clear':'settings',clear?{}:payload))}
    catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  return <Modal title="AI 연결" close={()=>{if(!busy)close()}}>
    <form onSubmit={e=>{e.preventDefault();submit()}}>
      <p>내 계정으로 상담하고 연구해요. 학습과 파일 처리는 이 컴퓨터에서 실행됩니다.</p>
      <div className="switch">{['openai','codex-cli'].map((p,i)=>
        <button type="button" disabled={busy} aria-pressed={p===provider} onClick={()=>{reveal(false);set({...fields,provider:p})}} key={p}>{i?'Codex CLI':'OpenAI API'}</button>)}</div>
      {openai&&<><label>API 키<div className="withicon"><input autoFocus autoComplete="off" type={show?'text':'password'} disabled={busy}
        placeholder={conn.has_key?'기존 키 사용 · 바꾸려면 새 키 입력':'sk-…'} required={!conn.has_key}
        value={fields.key} onChange={e=>set({...fields,key:e.target.value,api:'',apiEffort:''})}/>
        <button type="button" className="icon" onClick={()=>reveal(!show)} aria-label={show?'키 숨기기':'키 표시'}>{show?<EyeOff/>:<Eye/>}</button></div></label>
        <label className="check"><input type="checkbox" checked={fields.save} onChange={e=>set({...fields,save:e.target.checked})}/>Windows 자격 증명 관리자에 키 저장</label>
        <small>키를 입력하면 모델 목록을 자동으로 조회해요. 저장하지 않은 키는 앱 종료 시 지워집니다.</small>
      </>}
      {openai||conn.codex?<>
        <div className="model-picker">
          <label htmlFor="studio-model">모델</label>
          <button type="button" className="plain" disabled={!canLoad||busy||loading} onClick={()=>refresh(version+1)}>
            {loading?<LoaderCircle className="spin"/>:<RefreshCw/>}목록 새로고침
          </button>
          <select id="studio-model" required disabled={busy||!canLoad||loading||(!models.length&&openai)} aria-busy={loading}
            value={loading?'':model} onChange={e=>{fail('');set(openai?{...fields,api:e.target.value,apiEffort:''}:{...fields,codex:e.target.value,codexEffort:''})}}>
            {loading?<option value="">모델을 불러오는 중…</option>:openai?
              <option value="" disabled>{!canLoad?'먼저 API 키를 입력하세요':models.length?'모델을 선택하세요':'조회된 모델이 없어요'}</option>:
              <option value="codex-default">Codex 기본값{catalog?.default&&catalog.default!=='codex-default'?' · '+catalog.default:''}</option>}
            {models.map(m=><option key={m.id} value={m.id}>{m.name||m.id}</option>)}
          </select>
        </div>
        {catalog?.note&&<small role="status">{catalog.note}</small>}
        <label>추론 강도
          <select id="studio-effort" disabled={busy||loading||!model||!efforts.length} value={effort}
            onChange={e=>set({...fields,[openai?'apiEffort':'codexEffort']:e.target.value})}>
            <option value="">자동{automatic?' · '+effortName(automatic):''}</option>
            {efforts.map(x=><option key={x} value={x}>{effortName(x)} ({x})</option>)}
          </select>
        </label>
        <small>새 프로젝트의 연구에 적용해요. 강도가 높을수록 시간과 사용량이 늘 수 있어요. 자료 분류와 상담은 짧게 진행해요.</small>
        {openai?<small>API 모델마다 지원하는 강도가 달라요. 확실하지 않으면 자동을 선택하세요.</small>:
          !loading&&!efforts.length&&<small>지원하는 강도 목록이 없어 Codex 기본 설정을 사용해요.</small>}
      </>:<p>이 컴퓨터에 Codex CLI를 설치하고 로그인한 뒤 연결 설정을 다시 열어 주세요.</p>}
      {error&&<p role="alert">{error}</p>}
      <div className="buttons wrap">{(conn.ready||conn.saved)&&<button type="button" className="plain danger" disabled={busy} onClick={()=>submit(true)}>{conn.has_key?'연결 해제 및 키 삭제':'연결 해제'}</button>}
      <button disabled={!canSubmit} className="primary">{busy?<LoaderCircle className="spin"/>:<Check/>}{openai?'연결 확인':'Codex 사용'}</button></div>
    </form>
  </Modal>
}

export function Composer({text,change,submit,disabled,children,placeholder}:{text:string,change:(s:string)=>void,submit:()=>void,disabled:boolean,children:ReactNode,placeholder:string}){
  const box=useRef<HTMLTextAreaElement>(null)
  useEffect(()=>{if(box.current){box.current.style.height='auto';box.current.style.height=Math.min(box.current.scrollHeight,160)+'px'}},[text])
  return <div className="composer">
    <textarea ref={box} rows={2} aria-label="메시지" placeholder={placeholder} value={text} onChange={e=>change(e.target.value)}
      onKeyDown={e=>{if(!disabled&&!e.nativeEvent.isComposing&&e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit()}}}/>
    <div className="row">{children}<button className="send" disabled={disabled} onClick={submit} aria-label="보내기"><ArrowUp size={21}/></button></div>
  </div>
}

export function FilePicker({choose,label='파일 첨부',filled=false,multiple=false,accept='.csv,.xlsx'}:{choose:(files:File[])=>void,label?:string,filled?:boolean,multiple?:boolean,accept?:string}){
  const ref=useRef<HTMLInputElement>(null)
  return <><button className={filled?'primary':'soft'} onClick={()=>ref.current?.click()}><Paperclip/>{label}</button>
  <input hidden aria-label={label+' 선택'} ref={ref} type="file" multiple={multiple} accept={accept} onChange={e=>{if(e.target.files?.length)choose(Array.from(e.target.files));e.target.value=''}}/></>
}

export function Budget({tokens,mins,set}:{tokens:number|null,mins:number|null,set:(t:number|null,m:number|null)=>void}){
  const [edit,open]=useState(false)
  const [minutes,change]=useState('')
  const selected=minutes===''?null:Number(minutes)
  const current=modes.find(m=>m.mins===mins)
  const label=mins==null?(tokens==null?'시간·토큰 상한 없음':'토큰 한도 설정'):current?current.name+' · '+mins+'분':'직접 설정'
  return <><button className="plain" onClick={()=>{change(String(mins??''));open(true)}}><SlidersHorizontal/>{label}<ChevronDown size={14}/></button>
    {edit&&<Modal title="연구 시간과 토큰" close={()=>open(false)}>
      <p>시간과 토큰은 각각 비워 두면 한도가 없어요. 답변을 기다리는 시간은 작업 시간에서 빼요.</p>
      {modes.map(m=><button className="option" key={m.name} aria-pressed={selected===m.mins} onClick={()=>change(String(m.mins??''))}><strong>{m.name}</strong><span>{m.mins==null?'기본값':m.mins<60?m.mins+'분':m.mins/60+'시간'}</span>{selected===m.mins&&<Check/>}</button>)}
      <form onSubmit={e=>{e.preventDefault();const value=new FormData(e.currentTarget).get('tokens');set(value?Number(value):null,selected);open(false)}}>
        <div className="pair"><label>작업 시간(분)<input name="minutes" type="number" placeholder="상한 없음" value={minutes} onChange={e=>change(e.target.value)} min={1} max={Math.floor(Number.MAX_SAFE_INTEGER/60)}/></label>
          <label>토큰 한도 (선택)<input name="tokens" type="number" placeholder="상한 없음" defaultValue={tokens??''} min={10000} max={Number.MAX_SAFE_INTEGER}/></label></div>
        <p>상담부터 사용량을 합산해요. 호출이 많아질수록 계정 사용량과 요금이 늘어날 수 있어요.</p>
        <small>한도를 정하면 다음 요청을 보낼 여유가 없을 때 AI 호출을 멈춰요. 진행 중인 작업은 한도를 넘길 수 있어요.</small>
        <div className="buttons"><button className="primary">적용</button></div>
      </form>
    </Modal>}</>
}

export function FileInfo({profile,remove}:{profile:Profile,remove?:()=>void}){
  const {tables,files}=profile
  return <div className="attachment"><FileSpreadsheet/><div><strong>{tables?`표 ${nice(tables.length)}개 · 총 ${nice(profile.rows)}행`:profile.filename}</strong>
    {tables?<details><summary>표별 열 이름 확인</summary>
      {tables.map((table,i)=><div key={i}><b>{i+1}. {files?.[i]}</b> · {nice(table.rows)}행
        <small>{table.columns.join(', ')}</small>{table.warnings.map((w,j)=><small key={j}>{w}</small>)}</div>)}
    </details>:<small>{nice(profile.rows)}행 · {profile.columns.length}열</small>}
    {!tables&&profile.files&&<details><summary>첨부한 파일 {profile.files.length}개</summary>
      <small>{profile.files.join(' · ')}</small><small>{profile.warnings.join(' ')}</small></details>}</div>
    {remove&&<button className="icon" aria-label="첨부 삭제" onClick={remove}><X/></button>}</div>
}

export function ProjectEntry({profile,children,replace,remove,busy}:{profile:Profile|undefined,children:ReactNode,
  replace:()=>void,remove:()=>void,busy:boolean}){
  const inspection=profile?.local_parquet_inspection
  if(!profile||!inspection)return <>{children}</>
  return <>
    <h1>파일 확인만 완료</h1>
    <p role="status">파일의 크기와 형식만 확인했어요. 행 값은 읽지 않았고, 이 파일로 상담·연구·최종평가를 시작할 수 없어요.</p>
    <div className="attachment"><FileSpreadsheet/><div><strong>{profile.filename}</strong>
      <small>파일 크기 {nice(inspection.source_bytes)} 바이트</small>
      <small>파일에 기록된 행·열: {nice(profile.rows)}행 · {nice(profile.columns.length)}열</small>
      <details><summary>열 이름 확인</summary><small>{profile.columns.join(', ')}</small></details>
    </div><button type="button" className="icon" aria-label="첨부 삭제" onClick={remove} disabled={busy}><X/></button></div>
    <button type="button" className="soft" onClick={replace} disabled={busy}><Paperclip/>다른 파일 선택</button>
  </>
}

export function Intake({profile,settings,start,close,tokens,minutes,busy,error,message}:{profile:Profile,settings:Connection,
  start:(name:string,mode:ResearchMode,prices:number[],publicResearch:boolean)=>void,close:()=>void,tokens:number|null,minutes:number|null,busy:boolean,error:string,message:string}){
  const [name,rename]=useState(profile.filename.replace(/\.[^.]+$/,'').slice(0,80))
  const [research,setResearch]=useState<ResearchMode>('guided')
  const [publicResearch,setPublicResearch]=useState(false)
  const [rates,price]=useState(['',''])
  const ready=rates.every(v=>v!=='')
  const costs=rates.map(rate=>Number(rate)*(tokens??100000)/1e6)
  return <Modal title="상담 전 확인" close={()=>{if(!busy)close()}}>
    <form onSubmit={e=>{e.preventDefault();start(name,research,ready?rates.map(Number):[],publicResearch)}}>
      <FileInfo profile={profile}/>
      {profile.warnings.map(x=><small key={x}>{x}</small>)}
      {!profile.tables&&<details><summary>열 이름 확인</summary><p>{profile.columns.join(', ')}</p></details>}
      <p>원본은 각각 보관해요. AI가 표를 분류하고 연구 중에 예측에 도움이 되는 항목을 찾아요.</p>
      <label>프로젝트 이름<input required value={name} maxLength={80} onChange={e=>rename(e.target.value)}/></label>
      <fieldset className="research-modes" disabled={busy}>
        <legend>연구 방식</legend>
        {Object.entries(researchModes).map(([id,m])=><label key={id}>
          <input type="radio" name="research_mode" value={id} checked={research===id} onChange={()=>setResearch(id as ResearchMode)}/>
          <span><strong>{m.name}</strong><span>{m.when}</span><small>{m.hint}</small></span>
        </label>)}
        {research==='team'&&<small>세 관점이 시간을 함께 써요. 여유가 부족하면 단계별 연구로 전환해요.</small>}
      </fieldset>
      <fieldset className="public-research" disabled={busy} aria-describedby="public-research-info">
        <legend>예측에 도움이 될 추가 공개 자료를 AI가 알아서 조사해도 될까요?</legend>
        <div className="row wrap">
          <label><input type="radio" name="public_research" value="no" checked={!publicResearch} onChange={()=>setPublicResearch(false)}/>첨부 자료만 사용</label>
          <label><input type="radio" name="public_research" value="yes" checked={publicResearch} onChange={()=>setPublicResearch(true)}/>추가 조사 허용</label>
        </div>
        <small id="public-research-info">허용하면 이번 연구에서 공개 주제와 필요한 지역·기간 등의 조건만 조회해요. 원본 행과 개인정보는 검색어에 넣지 않아요.</small>
      </fieldset>
      <p className="well">{modelName(settings.model)} · 추론 강도 {effortName(settings.effort)}<br/>
        {minutes==null?'시간 상한 없음':nice(minutes)+'분'} · {tokens==null?'토큰 상한 없음':nice(tokens)+' 토큰 한도'}<br/>
        상담부터 계정 사용량에 포함되며 요금이 늘어날 수 있어요.
        {(minutes!=null||tokens!=null)&&' 진행 중인 작업은 설정한 한도를 넘길 수 있어요.'}</p>
      {settings.provider==='openai'&&<details><summary>내 모델 단가로 비용 계산 (선택)</summary>
        <div className="pair">{['입력','출력'].map((key,i)=><label key={key}>{key} 100만 토큰당 USD
          <input type="number" value={rates[i]} min="0" max="100000" step="any" placeholder="계정 단가" required={rates[1-i]!==''}
            onChange={e=>price(rates.map((x,n)=>i===n?e.target.value:x))}/></label>)}</div>
        {ready&&<p>{tokens==null?'10만 토큰당':'설정한 토큰을 모두 쓸 경우'} 입력과 출력 비율에 따라 약 ${Math.min(...costs).toFixed(2)} ~ ${Math.max(...costs).toFixed(2)} USD입니다. 캐시 할인은 제외해요.</p>}
      </details>}
      <label className="check"><input type="checkbox" required/>상담 내용, 자료 요약과 실험 결과를 선택한 AI에 보내고 이 PC에서 생성된 모델 코드를 실행하는 데 동의합니다.</label>
      <small>개인정보와 기밀은 먼저 제거하세요. 모델 연구는 상담 제안을 수락한 뒤 시작합니다.</small>
      {error&&<p role="alert">{error}</p>}
      <div className="buttons"><button className="plain" type="button" disabled={busy} onClick={close}>돌아가기</button>
      <button className="primary" disabled={busy||!message.trim()}>상담 시작</button></div>
    </form>
  </Modal>
}

export function Help({close,desktop}:{close:()=>void,desktop:boolean}){
  return <Modal title="처음 사용하시나요?" close={close}>
    {desktop&&<><h3>파일과 폴더를 끌어 놓거나 첨부하세요</h3>
      <p>CSV, XLSX, TSV, Parquet, JSON, JSONL, CSV.GZ를 읽어요. ZIP 안의 표도 함께 읽어요. 텍스트 파일은 UTF-8로 준비하고 JSON은 표 한 행이 객체 하나가 되도록 배열로 저장하세요. JSONL은 한 줄에 객체 하나씩 넣어 주세요.</p>
      <p>자료가 크면 이 PC의 디스크를 활용해요. 파일을 읽는 데 시간이 더 걸릴 수 있어요.</p></>}
    <h3>AI 상담을 받으려면 계정을 연결하세요</h3><p>OpenAI API 키를 사용하거나 이미 로그인된 Codex CLI를 선택하세요. API 사용료는 연결한 계정에서 발생합니다.</p>
    <h3>자료를 첨부하고 상담을 시작하세요</h3><p>원하는 결과가 있다면 한 줄로 적어주세요. 입력하지 않아도 상담을 시작할 수 있어요. 엑셀은 첫 데이터 시트를 읽어요. 예시 자료도 실제 AI를 호출하면 비용이 듭니다.</p>
    <h3>여러 표는 폴더째 첨부하세요</h3><p>{desktop&&'Ctrl이나 Shift를 누른 채 여러 폴더를 고르세요. '}각 표를 따로 보관한 뒤 AI가 용도를 분류해요. 함께 쓸 수 있는 표는 자동으로 연결하고, 중복되거나 다른 목적의 자료는 따로 남겨 둬요.{!desktop&&' 선택한 파일 합계와 합친 표는 각각 70MB까지예요.'}</p>
    <h3>상담에서는 업무에 필요한 것만 알려주세요</h3><p>무엇을 얼마나 미리 예측하고 싶은지, 어떤 결정에 쓸지, 어떤 실수가 더 부담되는지 아는 만큼만 말씀해 주세요. AI가 예측 항목과 검증 방법을 제안하고, 앱은 합의한 범위와 평가 자료를 보호해요.</p>
    <h3>추가 공개 자료 조사는 선택할 수 있어요</h3><p>상담 전에 허용하면 AI가 연구 중에 필요한 공개 자료를 찾아 검토해요. 허용하지 않으면 외부 조회 없이 첨부 자료만 사용해요.</p>
    <h3>상담에서 계획을 확인하세요</h3><p>조건을 수정하거나 제안을 수락하세요. 이후에는 추가 질문 없이 연구합니다. {desktop?'창을 닫아도 시스템 트레이에서 작업을 계속해요.':'탭은 닫아도 되지만 PC와 실행 창은 켜 두세요.'} 진행 중인 프로젝트는 한 번에 하나예요.</p>
    <h3>왼쪽 목록에서 결과를 다시 여세요</h3><p>이 PC에 분석용으로 변환한 입력 데이터와 상담 기록, 보고서가 남아요. 전체 폴더는 공유하지 마세요. 검증에 통과하면 기존 모델로 새 자료를 추가 비용 없이 예측할 수 있어요.</p>
    <div className="buttons"><button className="primary" onClick={close}>확인</button></div>
  </Modal>
}
