import {useEffect, useRef, useState, type ReactNode} from 'react'
import {ArrowUp, Check, ChevronDown, Eye, EyeOff, FileSpreadsheet, LoaderCircle, Paperclip, SlidersHorizontal, X} from 'lucide-react'
import {api,modes,nice,researchModes,type Connection,type Profile,type Options,type ResearchMode} from './api'

export function Modal({title,close,children}:{title:string,close:()=>void,children:ReactNode}){
  const ref=useRef<HTMLDialogElement>(null)
  useEffect(()=>{ref.current?.showModal()},[])
  return <dialog ref={ref} onCancel={e=>{e.preventDefault();close()}} aria-label={title}>
    <div className="modalhead"><h2>{title}</h2><button className="icon" onClick={close} aria-label="닫기"><X/></button></div>
    {children}
  </dialog>
}

export function Settings({conn,close,update}:{conn:Connection,close:()=>void,update:(c:Connection)=>void}){
  const [fields,set]=useState({...conn,key:'',save:conn.saved})
  const [show,reveal]=useState(false)
  const [error,fail]=useState('')
  const [busy,wait]=useState(false)
  const openai=fields.provider==='openai'
  async function submit(clear=false){
    wait(true);fail('')
    const {provider,model,key,effort,save}=fields
    try{update(await api<Connection>(clear?'clear':'settings',clear?{}:{provider,model:model.trim(),key,effort,save}))}
    catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  return <Modal title="AI 연결" close={()=>{if(!busy)close()}}>
    <form onSubmit={e=>{e.preventDefault();submit()}}>
      <p>내 계정으로 상담하고 연구해요. 학습과 파일 처리는 이 컴퓨터에서 실행됩니다.</p>
      <div className="switch">{['openai','codex-cli'].map((p,i)=>
        <button type="button" aria-pressed={p===fields.provider} onClick={()=>set({...fields,provider:p})} key={p}>{i?'Codex CLI':'OpenAI API'}</button>)}</div>
      {openai?<><label>API 키<div className="withicon"><input autoFocus autoComplete="off" type={show?'text':'password'}
        placeholder={conn.has_key?'기존 키 사용 · 바꾸려면 새 키 입력':'sk-…'} required={!conn.has_key}
        value={fields.key} onChange={e=>set({...fields,key:e.target.value})}/>
        <button type="button" className="icon" onClick={()=>reveal(!show)} aria-label={show?'키 숨기기':'키 표시'}>{show?<EyeOff/>:<Eye/>}</button></div></label>
        <label className="check"><input type="checkbox" checked={fields.save} onChange={e=>set({...fields,save:e.target.checked})}/>Windows 자격 증명 관리자에 키 저장</label>
        <small>선택하지 않으면 직접 입력한 키는 서버 종료 시 잊습니다. 연결 확인은 모델 조회 권한만 검사해요.</small></>:
        <p>{conn.codex?'설치된 Codex의 로그인을 사용해요. 첫 상담에서 실제 모델 연결을 확인합니다.':'이 컴퓨터에 Codex CLI를 설치하고 로그인해야 해요.'}</p>}
      <div className="pair"><label>모델 이름<input required value={fields.model} onChange={e=>set({...fields,model:e.target.value})}/></label>
      <label>추론 수준<select value={fields.effort} onChange={e=>set({...fields,effort:e.target.value})}>
        <option value="">자동</option>{['low','medium','high','xhigh'].map(x=><option key={x}>{x}</option>)}</select></label></div>
      <small>계정에서 사용할 수 있는 모델 이름을 입력하세요. 추론 수준을 지원하지 않는 모델은 자동으로 설정하세요.</small>
      {error&&<p role="alert">{error}</p>}
      <div className="buttons">{(conn.ready||conn.saved)&&<button type="button" className="plain danger" disabled={busy} onClick={()=>submit(true)}>연결 해제 및 키 삭제</button>}
      <button disabled={busy} className="primary">{busy?<LoaderCircle className="spin"/>:<Check/>}{openai?'연결 확인':'Codex 사용'}</button></div>
    </form>
  </Modal>
}

export function Composer({text,change,submit,disabled,children,placeholder}:{text:string,change:(s:string)=>void,submit:()=>void,disabled:boolean,children:ReactNode,placeholder:string}){
  const box=useRef<HTMLTextAreaElement>(null)
  useEffect(()=>{if(box.current){box.current.style.height='auto';box.current.style.height=Math.min(box.current.scrollHeight,160)+'px'}},[text])
  return <div className="composer">
    <textarea ref={box} rows={2} aria-label="메시지" maxLength={8000} placeholder={placeholder} value={text} onChange={e=>change(e.target.value)}
      onKeyDown={e=>{if(!disabled&&!e.nativeEvent.isComposing&&e.key==='Enter'&&!e.shiftKey){e.preventDefault();submit()}}}/>
    <div className="row">{children}<button className="send" disabled={disabled} onClick={submit} aria-label="보내기"><ArrowUp size={21}/></button></div>
  </div>
}

export function FilePicker({choose,label='파일 첨부',filled=false,multiple=false,accept='.csv,.xlsx'}:{choose:(files:File[])=>void,label?:string,filled?:boolean,multiple?:boolean,accept?:string}){
  const ref=useRef<HTMLInputElement>(null)
  return <><button className={filled?'primary':'soft'} onClick={()=>ref.current?.click()}><Paperclip/>{label}</button>
  <input hidden aria-label={label+' 선택'} ref={ref} type="file" multiple={multiple} accept={accept} onChange={e=>{if(e.target.files?.length)choose(Array.from(e.target.files));e.target.value=''}}/></>
}

export function Budget({tokens,mins,set}:{tokens:number,mins:number,set:(t:number,m:number)=>void}){
  const [edit,open]=useState(false)
  const current=modes.find(m=>m.tokens===tokens&&m.mins===mins)
  return <><button className="plain" onClick={()=>open(true)}><SlidersHorizontal/>{current?.name||'직접 설정'}<ChevronDown size={14}/></button>
    {edit&&<Modal title="연구 예산" close={()=>open(false)}>
      {modes.map(m=><button className="option" key={m.name} onClick={()=>{set(m.tokens,m.mins);open(false)}}><strong>{m.name}</strong><span>{nice(m.tokens)} 토큰 · {m.mins}분</span>{current===m&&<Check/>}</button>)}
      <form onSubmit={e=>{e.preventDefault();const fd=new FormData(e.currentTarget);set(Number(fd.get('tokens')),Number(fd.get('minutes')));open(false)}}>
        <div className="pair"><label>전체 토큰 한도<input name="tokens" type="number" required defaultValue={tokens} min={10000} max={10000000}/></label>
          <label>작업 시간(분)<input name="minutes" type="number" required defaultValue={mins} min={1} max={10080}/></label></div>
        <p>상담과 데이터 분석부터 합산해 새 AI 호출 전에 확인합니다. 마지막 호출과 진행 중인 학습은 한도를 넘길 수 있어요. 답변을 기다리는 시간은 제외해요.</p>
        <div className="buttons"><button className="primary">적용</button></div>
      </form>
    </Modal>}</>
}

export function FileInfo({profile,remove}:{profile:Profile,remove?:()=>void}){
  return <div className="attachment"><FileSpreadsheet/><div><strong>{profile.filename}</strong>
    <small>{nice(profile.rows)}행 · {profile.columns.length}열{profile.large?' · 대용량 모드':''}</small>
    {profile.files&&<details><summary>첨부한 파일 {profile.files.length}개</summary>
      <small>{profile.files.join(' · ')}</small><small>{profile.warnings.join(' ')}</small></details>}</div>
    {remove&&<button className="icon" aria-label="첨부 삭제" onClick={remove}><X/></button>}</div>
}

export function Intake({profile,settings,start,close,tokens,minutes,busy,error,message}:{profile:Profile,settings:Connection,
  start:(name:string,opts:Options,mode:ResearchMode,prices:number[])=>void,close:()=>void,tokens:number,minutes:number,busy:boolean,error:string,message:string}){
  const [name,rename]=useState(profile.filename.replace(/\.[^.]+$/,'').slice(0,80))
  const [research,setResearch]=useState<ResearchMode>('guided')
  const [rates,price]=useState(['',''])
  const ready=rates.every(v=>v!=='')
  const costs=rates.map(rate=>Number(rate)*tokens/1e6)
  const [opts,update]=useState<Options>({mode:profile.dates.length?'auto':'static',id:profile.ids.length===1?profile.ids[0]:'',
    origin:profile.dates[0]||'',group:'',settled:'',lag:null})
  const select=(field:'id'|'origin'|'group'|'settled',title:string,empty:string)=>
    <label>{title}<select value={opts[field]} required={field==='origin'||field==='group'}
      onChange={e=>update({...opts,[field]:e.target.value,...(field==='settled'?{lag:null}:{})})}>
      <option value="">{empty}</option>{profile.columns.map(c=><option key={c}>{c}</option>)}</select></label>
  return <Modal title="상담 전 확인" close={()=>{if(!busy)close()}}>
    <form onSubmit={e=>{e.preventDefault();start(name,opts,research,ready?rates.map(Number):[])}}>
      <FileInfo profile={profile}/>
      {profile.warnings.map(x=><small key={x}>{x}</small>)}
      <details><summary>열 이름 확인</summary><p>{profile.columns.join(', ')}</p></details>
      <label>프로젝트 이름<input required value={name} maxLength={80} onChange={e=>rename(e.target.value)}/></label>
      {profile.dates.length>0&&<small>날짜로 보이는 열이 있어요. {profile.dates.join(', ')} 중 미래를 예측하는 기준일이 있으면 시간순을 선택하세요.</small>}
      <label>어떤 자료인가요?<select required value={opts.mode==='auto'?'':opts.mode} onChange={e=>update({...opts,mode:e.target.value})}>
        <option value="" disabled>검증할 방법을 선택하세요</option><option value="static">일반 자료 · 각 행이 독립적이에요</option>
        <option value="time">시간순 · 과거 자료로 미래를 예측해요</option><option value="group">묶음 · 같은 고객이나 상품이 여러 행에 있어요</option></select></label>
      {opts.mode==='time'&&<>{select('origin','예측하는 날짜','기준일을 선택하세요')}
        {select('settled','실제 결과를 알게 된 날짜','날짜 열이 없어요 · 일수 입력')}
        {!opts.settled&&<label>결과가 확정되기까지 걸린 일수<input type="number" required min={0} max={36500} placeholder="당일이면 0" value={opts.lag??''} onChange={e=>update({...opts,lag:e.target.value===''?null:Number(e.target.value)})}/></label>}</>}
      {opts.mode==='group'&&select('group','같은 대상끼리 묶는 열','예: 고객번호')}
      {select('id','행마다 고유한 번호가 있는 열 (선택)','없음')}
      <label>연구 방식<select value={research} onChange={e=>setResearch(e.target.value as ResearchMode)}>
        {Object.entries(researchModes).map(([id,m])=><option key={id} value={id}>{m.name}</option>)}
      </select></label>
      <small>{researchModes[research].hint}</small>
      <p className="well">{settings.model} · 최대 {nice(tokens)} 토큰 · {minutes}분<br/>상담도 사용량에 포함됩니다. 마지막 요청은 한도를 넘길 수 있고, 요금은 내 계정의 단가에 따라 달라요.</p>
      {settings.provider==='openai'&&<details><summary>내 모델 단가로 예상 비용 계산 (선택)</summary>
        <div className="pair">{['입력','출력'].map((key,i)=><label key={key}>{key} 100만 토큰당 USD
          <input type="number" value={rates[i]} min="0" max="100000" step="any" placeholder="계정 단가" required={rates[1-i]!==''}
            onChange={e=>price(rates.map((x,n)=>i===n?e.target.value:x))}/></label>)}</div>
        {ready&&<p>설정한 토큰을 모두 쓸 경우 입력과 출력 비율에 따라 약 ${Math.min(...costs).toFixed(2)} ~ ${Math.max(...costs).toFixed(2)} USD입니다. 캐시 할인과 마지막 호출 초과분은 제외해요.</p>}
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
      <p>CSV, XLSX, TSV, Parquet, JSON, JSONL, CSV.GZ를 읽어요. ZIP은 안에 있는 표를 골라 첨부하세요. 텍스트 파일은 UTF-8로 준비하고 JSON은 표 한 행이 객체 하나가 되도록 배열로 저장하세요. JSONL은 한 줄에 객체 하나씩 넣어 주세요.</p>
      <p>학습 자료가 70MB 또는 50만 행을 넘으면 대용량 모드로 전환해요. 예측할 열을 선택하면 AI 연결 없이도 XGBoost로 학습할 수 있어요. 새 데이터 예측은 기존 모델을 그대로 사용해요.</p></>}
    <h3>AI 상담을 받으려면 계정을 연결하세요</h3><p>OpenAI API 키를 사용하거나 이미 로그인된 Codex CLI를 선택하세요. API 사용료는 연결한 계정에서 발생합니다.</p>
    <h3>파일과 함께 목표를 적어주세요</h3><p>한 행에 한 건씩, 첫 줄은 열 이름으로 준비하세요. CSV 또는 XLSX의 첫 데이터 시트를 읽어요. 예시 자료도 실제 AI를 호출하면 비용이 듭니다.</p>
    <h3>여러 표는 폴더째 첨부하세요</h3><p>{desktop&&'Ctrl이나 Shift를 누른 채 여러 폴더를 고르세요. '}다른 위치의 자료는 폴더 추가로 불러오세요. 한 프로젝트에서 함께 쓸 파일만 체크하세요. 같은 열을 가진 표는 행을 이어 붙여요. 매출에 매장 정보를 붙이려면 매출 파일을 기준으로 정하고, 매장 정보에는 매장별로 한 행씩 준비하세요.{!desktop&&' 선택한 파일 합계와 합친 표는 각각 70MB까지예요.'}</p>
    <h3>상담에서 계획을 확인하세요</h3><p>조건을 수정하거나 제안을 수락하세요. 이후에는 추가 질문 없이 연구합니다. {desktop?'창을 닫아도 시스템 트레이에서 작업을 계속해요.':'탭은 닫아도 되지만 PC와 실행 창은 켜 두세요.'} 진행 중인 프로젝트는 한 번에 하나예요.</p>
    <h3>왼쪽 목록에서 결과를 다시 여세요</h3><p>이 PC에 원본과 상담 기록, 보고서가 남아요. 전체 폴더는 공유하지 마세요. 검증에 통과하면 새 자료를 추가 비용 없이 예측할 수 있어요.</p>
    <div className="buttons"><button className="primary" onClick={close}>확인</button></div>
  </Modal>
}
