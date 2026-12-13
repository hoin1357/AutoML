import {useEffect,useState} from 'react'
import {Clock3,Cpu,Database,LoaderCircle,Square} from 'lucide-react'
import {live,nice,type Connection,type Desktop,type LargeOptions,type Profile,type Project} from './api'
import {FileInfo,Modal} from './controls'

export function Hardware({device}:{device:Desktop}){
  return <div className="hardware"><strong><Cpu/>이 PC · v4.0 베타</strong>
    <small>CPU {device.cpu_threads}스레드 · 메모리 {nice(device.ram_gb)} GB</small>
    <small>{device.gpu||'CPU 학습 사용 가능'}</small>
  </div>
}

export function LargeIntake({profile,conn,start,close,busy,error}:{profile:Profile,conn:Connection,
  start:(name:string,opts:LargeOptions)=>void,close:()=>void,busy:boolean,error:string}){
  const [name,rename]=useState(profile.filename.replace(/\.[^.]+$/,'').slice(0,80))
  const {columns,dates}=profile
  const [target,aim]=useState('')
  const [task,changeTask]=useState<LargeOptions['task']>('regression')
  const [mode,split]=useState(dates.length?'time':'static')
  const [origin,date]=useState(dates[0]||'')
  const [group,groupBy]=useState('')
  const [advice,advise]=useState(false)
  const [omit,exclude]=useState(()=>new Set([...profile.ids,...columns.filter(x=>/(^|[ _-])id$|행번호|식별자/i.test(x))]))
  const inputs=columns.filter(c=>c!==target)
  const features=inputs.filter(c=>!omit.has(c))
  function column(title:string,value:string,change:(s:string)=>void){
    return <label>{title}<select required value={value} onChange={e=>change(e.target.value)}>
      <option value="" disabled>열 선택</option>{inputs.map(c=><option key={c}>{c}</option>)}</select></label>
  }
  return <Modal title="대용량 학습 설정" close={()=>{if(!busy)close()}}>
    <form className="largeform" onSubmit={e=>{
      e.preventDefault()
      start(name,{target,task,features,mode,origin:mode==='time'?origin:'',group:mode==='group'?group:'',advice})
    }}>
      <FileInfo profile={profile}/>
      {!profile.files&&profile.warnings.map((warning,i)=><small key={i}>{warning}</small>)}
      <small>이 PC에서 XGBoost로 학습해요. 일부 자료로 설정을 비교하고, 학습에 쓰지 않은 자료로 최종 성능을 확인해요.</small>
      <label>프로젝트 이름<input required value={name} maxLength={80} onChange={e=>rename(e.target.value)}/></label>
      <div className="pair">
        <label>예측할 열<select required value={target} onChange={e=>{
          const next=e.target.value
          aim(next)
          if(next===origin)date('')
          if(next===group)groupBy('')
        }}><option value="" disabled>열 선택</option>{columns.map(c=><option key={c}>{c}</option>)}</select></label>
        <label>예측 종류<select value={task} onChange={e=>changeTask(e.target.value==='binary'?'binary':'regression')}>
          <option value="regression">수치 예측</option><option value="binary">0·1 분류</option>
        </select></label>
      </div>
      <div className={mode==='static'?'':'pair'}>
        <label>평가 방법<select value={mode} onChange={e=>split(e.target.value)}>
          <option value="static">무작위 · 독립된 행</option>
          <option value="time">시간순 · 미래 예측</option>
          <option value="group">묶음 · 새 대상 예측</option>
        </select></label>
        {mode==='time'&&column('날짜 또는 순서 열',origin,date)}
        {mode==='group'&&column('묶음 기준 열',group,groupBy)}
      </div>
      {target&&<>
        <div className="filetotal"><strong>학습에 쓸 열 {features.length} / {inputs.length}개</strong>
          <button type="button" onClick={()=>exclude(features.length===inputs.length?new Set(inputs):new Set())}>
            {features.length===inputs.length?'전체 해제':'전체 선택'}</button>
        </div>
        <small>예측 시점에 알 수 있는 열만 선택하세요. 예를 들어 내일 매출을 예측할 때 내일의 실제 방문객 수는 빼야 해요.</small>
        <div className="features">{inputs.map(c=><label key={c} className="check"><input type="checkbox" checked={!omit.has(c)} onChange={e=>{
          const next=new Set(omit)
          if(e.target.checked)next.delete(c);else next.add(c)
          exclude(next)
        }}/><span>{c}</span></label>)}</div>
      </>}
      {conn.ready?<label className="check"><input type="checkbox" checked={advice} onChange={e=>advise(e.target.checked)}/>
        의뢰 내용, 열 이름, 학습 조건과 학습 자료 요약을 {conn.provider==='codex-cli'?'Codex CLI':'OpenAI API'}로 보내 조언 받기 (선택, 계정 사용량 발생)</label>:
        <small>AI 연결 없이 학습할 수 있어요. 조언도 받으려면 작업실에서 먼저 AI를 연결하세요.</small>}
      {error&&<p role="alert">{error}</p>}
      <div className="buttons"><button className="plain" type="button" disabled={busy} onClick={close}>돌아가기</button>
        <button className="primary" disabled={busy||!target||!name.trim()||!features.length}>
          {busy?<LoaderCircle className="spin"/>:<Database/>}학습 시작</button>
      </div>
    </form>
  </Modal>
}

export function Elapsed({job}:{job:Project}){
  const [now,tick]=useState(Date.now()/1000)
  useEffect(()=>{if(!live(job))return;const t=setInterval(()=>tick(Date.now()/1000),1000);return ()=>clearInterval(t)},[job.status])
  const sec=Math.max(0,Math.floor((job.ended||now)-(job.started||job.created)))
  return <span>{Math.floor(sec/60)}분 {sec%60}초</span>
}

export function LargeProgress({job,stop,retry}:{job:Project,stop:()=>void,retry:()=>void}){
  return <section className="results">
    <small className="eyebrow"><Database/>대용량 모드 · XGBoost</small>
    <h1>{live(job)?'이 PC에서 학습하고 있어요':job.status==='cancelled'?'학습을 중단했어요':'학습이 끝나지 않았어요'}</h1>
    <FileInfo profile={job.profile}/>
    <p className="prose">{job.message}</p>
    {live(job)&&<div className="thinking" role="status"><LoaderCircle className="spin"/>{job.stage_message||'자료를 준비하고 있어요.'}</div>}
    <div className="row"><Clock3/>경과 시간 <Elapsed job={job}/></div>
    {job.advice&&<p className="well prose">{job.advice}</p>}
    {job.error&&<p role="alert">{job.error}</p>}
    <div className="done">{live(job)?<button className="soft danger" onClick={stop}><Square/>작업 중단</button>:
      <button className="soft" onClick={retry}>이 파일로 다시 준비</button>}</div>
  </section>
}
