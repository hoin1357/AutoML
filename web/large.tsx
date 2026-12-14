import {useEffect,useState} from 'react'
import {Clock3,Cpu,Database,LoaderCircle,Square} from 'lucide-react'
import {live,nice,type Desktop,type Project} from './api'
import {FileInfo} from './controls'

export function Hardware({device}:{device:Desktop}){
  return <div className="hardware"><strong><Cpu/>이 PC · v4.0 베타</strong>
    <small>CPU {device.cpu_threads}스레드 · 메모리 {nice(device.ram_gb)} GB</small>
    <small>{device.gpu||'CPU 학습 사용 가능'}</small>
  </div>
}

export function Elapsed({job}:{job:Project}){
  const [now,tick]=useState(Date.now()/1000)
  useEffect(()=>{if(!live(job)||job.waiting_since)return;tick(Date.now()/1000);const t=setInterval(()=>tick(Date.now()/1000),1000);return ()=>clearInterval(t)},[job.status,job.waiting_since])
  const sec=Math.max(0,Math.floor((job.waiting_since||job.ended||now)-(job.started||job.created)-(job.waited_seconds||0)))
  return <span>{Math.floor(sec/60)}분 {sec%60}초</span>
}

export function LegacyProgress({job,stop,retry}:{job:Project,stop:()=>void,retry:()=>void}){
  return <section className="results">
    <small className="eyebrow"><Database/>XGBoost</small>
    <h1>{live(job)?'이 PC에서 학습하고 있어요':job.status==='cancelled'?'학습을 중단했어요':'학습이 끝나지 않았어요'}</h1>
    <FileInfo profile={job.profile}/>
    <p className="prose">{job.message}</p>
    {live(job)&&<div className="thinking" role="status"><LoaderCircle className="spin"/>{job.stage_message||'자료를 준비하고 있어요.'}</div>}
    <div className="row"><Clock3/>경과 시간 <Elapsed job={job}/></div>
    {job.advice&&<p className="well prose">{job.advice}</p>}
    {job.error&&<p role="alert">{job.error}</p>}
    <div className="done">{live(job)?<button className="soft danger" onClick={stop}><Square/>작업 중단</button>:
      <button className="soft" onClick={retry}>이 파일로 새 상담 준비</button>}</div>
  </section>
}
