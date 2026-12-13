import {useState,useEffect,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity,ArrowDownToLine,ArrowUpRight,Check,ChevronRight,CircleHelp,FileCheck2,FileDown,
  House,KeyRound,LoaderCircle,MessageSquare,PanelLeft,Plus,Settings2,Square,TriangleAlert,X,ChartNoAxesCombined,FolderOpen,Paperclip} from 'lucide-react'
import {api,live,modes,nice,outcomes,researchModes,sample,stageNames,upload,type Connection,type Options,type Profile,type Project,type ResearchMode,type Summary,type Desktop,type LargeOptions} from './api'
import {Budget,Composer,FileInfo,FilePicker,Help,Intake,Modal,Settings} from './controls'
import {dropped,FolderPicker,picked,tables,TableSelection,useNativePicker,type TableFile,type NativeSelection} from './folder'
import {Elapsed,Hardware,LargeIntake,LargeProgress} from './large'

function Mark(){
  return <svg className="mark" viewBox="0 0 32 32" fill="currentColor" aria-hidden>
    <path d="M1 26 12.3 5.5a4.3 4.3 0 0 1 7.5 0L31 26h-6.6L16 10.3 7.5 26z"/>
    <path d="M11 26 16 16.5 21 26z"/>
  </svg>
}

// A family of forecast curves, drawn locally at any pixel density.
function Trace(){
  return <svg className="trace" viewBox="0 0 360 108" fill="none" aria-hidden>
    <defs><linearGradient id="ink"><stop stopColor="#5566eb" stopOpacity="0"/><stop offset=".32" stopColor="#475aee"/>
      <stop offset=".62" stopColor="#7664f2"/><stop offset=".99" stopColor="#9cb9ff" stopOpacity="0"/></linearGradient></defs>
    {Array.from({length:33},(_,i)=>{
      const z=i/32
      const d='M 0 '+(75-28*z)+' C 47 '+(78-25*z)+' 72 '+(9+95*z)+' 121 '+(47+26*z)+' S 173 '+(90-74*z)+' 212 '+(42+38*z)+' S 252 '+(7+42*z)+' 281 '+(37+24*z)+' S 318 83 360 49'
      return <path key={i} d={d} stroke="url(#ink)" strokeWidth={i===0||i===32?1.45:.85} opacity={.25+.6*Math.abs(z-.55)}/>
    })}
    {[ [71,42],[121,47],[212,80],[281,37] ].map(([x,y])=><g key={x}><path d={'M'+x+' '+y+'V99'} stroke="#9ca7f4" opacity=".55" strokeDasharray="2 3"/>
      <circle cx={x} cy={y} r="3.7" fill="#5965ee" stroke="white" strokeWidth="1.6"/></g>)}
  </svg>
}
function Turn({text}:{text:string}){
  const lines=text.split('\n')
  const plan=lines.find(x=>x.startsWith('제안 — '))
  if(!plan||lines.length<5)return <div className="prose">{text}</div>
  const questions=lines.filter(x=>x.includes('?')||x.startsWith('확인 질문'))
  return <><h3>이렇게 진행해 볼까요?</h3><div className="prose">{plan.slice(5)}</div>
    <details className="terms"><summary>계획과 평가 조건 전체 보기</summary><div className="prose">{text}</div></details>
    {questions.filter(x=>x!==plan).map((q,i)=><p key={i}>{q}</p>)}</>
}

function Tracker({job,stop}:{job:Project,stop:()=>void}){
  const {stages={},researching}=job.progress
  const design=stages.design_run
  return <aside className="tracker">
    <h3><Activity/>연구 현황</h3>
    {Object.entries(stageNames).map(([id,name])=>{
      let s=stages[id]?.status
      if(!live(job)&&s==='running')s='failed'
      return <div key={id} className={'step '+(s||'')}>
        {s==='completed'?<Check/>:s==='running'?<LoaderCircle className="spin"/>:s==='failed'?<X/>:<i/>}
        {id==='intake'&&researching?'데이터 구조 분석':name}
      </div>
    })}
    <div className="budget">
      <div>누적 사용량 <strong>{nice(job.tokens||0)} 토큰</strong></div>
      <progress max={job.max_tokens} value={job.tokens||0}/>
      {job.cost!=null&&<div>예상 비용 (할인 전) <span>{job.cost.toFixed(3)} USD</span></div>}
      <div>연구 방식 <span>{researchModes[job.research_mode??'legacy'].name}</span></div>
      <div>전체 토큰 한도 <span>{nice(job.max_tokens)}</span></div>
      <div>작업 시간 한도 <span>{job.max_seconds/60}분</span></div>
      <div>경과 시간 <Elapsed job={job}/></div>
      {design?.turns!=null&&<div>모델 연구 <span>{design.turns}회</span></div>}
      {design?.screen_attempts!=null&&<div>빠른 실험 <span>{design.screen_attempts}개</span></div>}
      {design?.candidate_attempts!=null&&<div>전체 실험 <span>{design.candidate_attempts}개</span></div>}
      <small>{job.model} · {job.provider==='openai'?'OpenAI API':'Codex CLI'}</small>
    </div>
    {live(job)&&<button className="plain danger" onClick={stop}><Square/>작업 중단</button>}
  </aside>
}

function Results({job,reload,desktop}:{job:Project,reload:()=>void,desktop:boolean}){
  const base='projects/'+job.id
  const url='/api/'+base+'/files/'
  const result=job.large_result
  const score=result?{...result,primary_metric:result.metric}:job.progress.holdout
  const reduction=score?.score!=null&&score.baseline_score&&score.baseline_score>0&&
    (result||['mae','rmse','avg_decision_cost','asymmetric_cost'].includes(score.primary_metric||''))?
    (1-score.score/score.baseline_score)*100:null
  const [busy,wait]=useState(false)
  const [notice,notify]=useState('')
  const [error,fail]=useState('')
  async function predict(choice:NativeSelection|File){
    notify('');fail('')
    const native=!(choice instanceof File)
    const r=await api<{rows:number,actions?:number}>(base+(native?'/desktop-predict':'/predict'),native?choice:upload(choice))
    notify(nice(r.rows)+'건을 예측했어요.'+(r.actions!=null?' 이 중 '+nice(r.actions)+'건이 검토 대상입니다.':''))
    reload()
  }
  const picker=useNativePicker(desktop&&job.can_predict,fail,predict,true)
  async function browserPredict(files:File[]){
    if(busy)return
    if(files.length!==1){fail('예측할 파일 하나를 선택하세요.');return}
    wait(true)
    try{await predict(files[0])}catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  return <div className="results">
    <small className="eyebrow"><FileCheck2/>{result?'대용량 학습 결과':'연구 결과'}</small>
    {result?<><h1>{result.target} 예측 결과</h1>
      <p>{result.model} · {result.device==='cuda'?'GPU (CUDA)':result.device.toUpperCase()} · 학습 {nice(result.train_rows)}행 · 평가 {nice(result.holdout_rows)}행 · <Elapsed job={job}/></p>
      {!job.can_predict&&<p className="well">비교 기준을 넘지 못해 새 데이터 예측은 보류했어요.</p>}
      {job.advice&&<details className="terms"><summary>AI 조언 보기</summary><p className="prose">{job.advice}</p></details>}
    </>:<h1>{outcomes[job.progress.status||'']||'분석 결과를 확인하세요.'}</h1>}
    {job.error&&<p role="alert">{job.error}</p>}
    {score?.score!=null&&<div className="scores"><div>최종 독립 평가 · {metric(score.primary_metric)}<b>{nice(score.score)}</b></div>
      {score.baseline_score!=null&&<div>같은 조건의 비교 규칙<b>{nice(score.baseline_score)}</b></div>}
      {reduction!=null&&Math.abs(reduction)>=0.05&&<div>규칙 대비 {reduction>0?'감소':'증가'}<b className={reduction>0?'gain':''}>{Math.abs(reduction).toFixed(1)}%</b></div>}</div>}
    <div className="row wrap"><a className="primary" href={url+'report'}><ArrowDownToLine/>보고서 다운로드</a>
      <a className="soft" href={url+'report?inline=true'} target="_blank" rel="noreferrer">새 창에서 보기<ArrowUpRight/></a>
      {!result&&<a className="plain" href={url+'markdown'}>텍스트 파일</a>}</div>
    {job.can_predict&&<section className={'predict'+(picker.drag?' drag':'')}
      onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!desktop)browserPredict(Array.from(e.dataTransfer.files))}}>
      <h3>새 데이터로 예측</h3>
      <p>{desktop?'입력 양식에 맞춘 파일이나 폴더를 끌어 놓거나 선택하세요.':'입력 양식에 맞춘 CSV나 XLSX를 이곳에 끌어 놓거나 선택하세요.'} 큰 자료도 이 PC에서 학습된 모델로 예측해요.</p>
      <div className="row wrap">{busy||picker.busy?<LoaderCircle className="spin"/>:desktop?<><button className="primary" onClick={()=>picker.pick('files')}><Paperclip/>예측할 파일 선택</button>
        <button className="soft" onClick={()=>picker.pick('folder')}><FolderOpen/>폴더 선택</button></>:<FilePicker label="예측할 파일 선택" choose={browserPredict} filled/>}
      <a className="plain" href={url+'template'}><FileDown/>입력 양식 받기</a></div>
      {picker.dialog}
      {notice&&<p role="status">{notice}</p>}{error&&<p role="alert">{error}</p>}
      {job.predictions.map(p=><a className="history" href={url+p.id} key={p.id}><FileDown/>예측 결과 CSV<span>{new Date(p.created*1000).toLocaleString('ko-KR')}</span></a>)}
    </section>}
    <iframe title="분석 보고서" sandbox="allow-downloads" src={url+'report?inline=true'}/>
  </div>
}

function metric(name=''){
  const labels:Record<string,string>={mae:'평균 절대오차 ↓',rmse:'평균 제곱근 오차 ↓',avg_decision_cost:'평균 비용 ↓',asymmetric_cost:'가중 비용 ↓',brier:'브라이어 점수 ↓',log_loss:'로그 손실 ↓',roc_auc:'ROC AUC ↑',pr_auc:'PR AUC ↑',f1:'F1 ↑',balanced_accuracy:'균형 정확도 ↑',ndcg:'NDCG ↑'}
  return labels[name]||name
}

function Experiments({job}:{job:Project}){
  const trials=job.experiments||[]
  return <div className="results">
    <h1>모델별 개발 성능</h1>
    <p>모델을 선택하기 위해 개발 자료에서 측정한 점수예요. 실제 사용 여부는 독립 평가가 끝난 후 보고서에서 확인하세요.</p>
    <div className="trials">{trials.map(t=><div key={t.number}>
      <div><strong>{t.number}. {t.family}</strong><small>{t.selected?'선정한 후보':t.qualified?'개발 기준 통과':'개발 기준 미충족'}</small></div>
      <div><small>{metric(t.metric)}</small><strong>{nice(t.score)}</strong></div>
    </div>)}</div>
    <small>↓ 낮을수록 좋음 · ↑ 높을수록 좋음</small>
  </div>
}

function Workspace({job,reload,apply,retry,desktop}:{job:Project,reload:()=>void,apply:(j:Project)=>void,retry:()=>void,desktop:boolean}){
  const [tab,select]=useState(job.report?'report':'chat')
  const [answer,write]=useState('')
  const [busy,wait]=useState(false)
  const [error,fail]=useState('')
  const [cancel,ask]=useState(false)
  const [details,expand]=useState(false)
  const last=useRef<HTMLDivElement>(null)
  const base='projects/'+job.id
  useEffect(()=>{if(job.report)select('report')},[job.report])
  useEffect(()=>{if(tab==='chat')last.current?.scrollIntoView({block:'start'})},[job.messages.length,tab,job.status])
  async function reply(text:string){
    if(!text.trim()||busy)return
    wait(true);fail('')
    try{
      await api(base+'/reply',{text,turn:job.turn})
      write('');reload()
    }catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  const confirm=cancel&&<Modal title="작업을 중단할까요?" close={()=>ask(false)}><p>{job.large?'현재 학습을 멈춥니다. 같은 자료로 다시 시작할 수 있어요.':'상담과 연구가 멈춥니다. 이미 처리한 AI 요청에는 비용이 발생할 수 있어요.'}</p>
    <div className="buttons"><button className="plain" onClick={()=>ask(false)}>계속 진행</button>
      <button className="primary" onClick={async()=>{ask(false);try{apply(await api<Project>(base+'/cancel',{}))}catch(e){fail((e as Error).message)}}}>중단하기</button></div></Modal>
  if(job.large)return <div className="mainpane">
    {job.report?<Results job={job} reload={reload} desktop={desktop}/>:<LargeProgress job={job} stop={()=>ask(true)} retry={retry}/>}
    {error&&<p role="alert">{error}</p>}{confirm}</div>
  const current=Object.keys(job.progress.stages||{}).pop()||'reserve_data'
  const studying=current!=='intake'||job.progress.researching
  const active=job.status==='waiting'
  const footer=<div className="workfooter">
    {active&&job.offer&&<div className="decide row wrap"><button className="primary" disabled={busy} onClick={()=>reply('수락')}><Check/>계획 수락</button>
      <button className="soft" disabled={busy} onClick={()=>reply('원안 유지')}>원안 유지</button>
      <button className="plain" disabled={busy} onClick={()=>reply('거절')}>거절</button>
      <small>수락하면 추가 질문 없이 진행해요.</small></div>}
    {active&&<Composer text={answer} change={write} submit={()=>reply(answer)} disabled={busy||!answer.trim()}
      placeholder={job.offer?'바꾸고 싶은 조건이 있으면 적어주세요.':'답변을 입력하세요.'}><small>Shift + Enter로 줄바꿈</small></Composer>}
    {job.status==='running'&&<div className="thinking"><LoaderCircle className="spin"/>{studying?(job.progress.researching&&current==='intake'?'데이터 구조 분석':stageNames[current])+' 진행 중':'상담 내용을 검토하고 있어요.'}</div>}
    {!live(job)&&<div className="done">
      {job.error&&<p role="alert">{job.error}</p>}
      {job.report?<button className="primary" onClick={()=>select('report')}><FileCheck2/>보고서 확인</button>:
        job.status==='completed'?<p>{outcomes[job.progress.status||'']||'상담이 끝났습니다.'}</p>:<>
        <p>작업이 중단됐습니다. 다시 시작하면 새 상담으로 진행되며 사용료가 발생할 수 있습니다.</p>
        <button className="soft" onClick={retry}>이 파일로 다시 준비</button></>}
    </div>}
    {error&&<p role="alert">{error}</p>}
  </div>
  return <><div className="tabs">
    <button className={tab==='chat'?'on':''} onClick={()=>select('chat')}><MessageSquare/>상담</button>
    {!!job.experiments?.length&&<button className={tab==='trials'?'on':''} onClick={()=>select('trials')}>실험 {job.experiments.length}</button>}
    {job.report&&<button className={tab==='report'?'on':''} onClick={()=>select('report')}><ChartNoAxesCombined/>결과 및 보고서</button>}
    <button className="toggle" onClick={()=>expand(!details)}><Activity/>{details?'닫기':'연구 현황'}</button>
  </div>
  <div className="working">
    <div className="mainpane">{tab==='report'?<Results job={job} reload={reload} desktop={desktop}/>:tab==='trials'?<Experiments job={job}/>:<>
      <div className="scroll"><div className="thread">
        <FileInfo profile={{...job.profile,filename:job.filename}}/>
        {job.messages.map((m,i)=><div key={i} className={m.role} ref={i===job.messages.length-1?last:null}>
          {m.role==='user'?m.text:<><div className="author"><Mark/>AutoML</div><Turn text={m.text}/></>}</div>)}
      </div></div>{footer}</>}
    </div>
    <div className={details?'side open':'side'}><Tracker job={job} stop={()=>ask(true)}/></div>
  </div>
  {confirm}</>
}


const session=new URLSearchParams(location.hash.slice(1)).get('launch')
if(session)history.replaceState(null,'',location.pathname)
function App(){
  const [projects,list]=useState<Summary[]>([])
  const [conn,configure]=useState<Connection>()
  const [job,show]=useState<Project>()
  const [modal,open]=useState('')
  const [busy,wait]=useState(false)
  const [error,fail]=useState('')
  const [note,notify]=useState('')
  const [sidebar,toggle]=useState(innerWidth>800)
  const [message,write]=useState('')
  const [profile,attach]=useState<Profile>()
  const [items,review]=useState<TableFile[]>([])
  const [device,detect]=useState<Desktop>()
  const [tokens,budget]=useState(modes[0].tokens)
  const [mins,duration]=useState(modes[0].mins)
  const [drag,hover]=useState(false)
  const [lost,offline]=useState(false)
  const [continueSetup,after]=useState(false)
  const current=useRef('')
  const setError=(e:unknown)=>fail(e instanceof Error?e.message:'작업을 완료하지 못했어요.')
  async function refresh(){
    try{list(await api<Summary[]>('projects'))}catch(e){setError(e)}
  }
  async function load(id:string){
    current.current=id
    if(innerWidth<=800)toggle(false)
    try{
      const project=await api<Project>('projects/'+id)
      if(current.current===id){show(project);fail('');offline(false)}
    }catch(e){setError(e)}
  }
  useEffect(()=>{
    async function init(){
      try{
        if(session)await api('session',{},session)
        const [settings,desktop]=await Promise.all([api<Connection>('settings'),api<Desktop>('desktop')])
        if(desktop.enabled)detect(desktop)
        configure(settings)
        await refresh()
        const id=location.hash.slice(1)
        if(/^[a-f0-9]{32}$/.test(id))load(id)
      }catch(e){setError(e)}
    }
    init()
  },[])
  const active=job&&live(job)
  useEffect(()=>{
    if(!job||!active)return
    const id=job.id
    const events=new EventSource('/api/projects/'+id+'/events')
    events.onmessage=e=>{
      if(id!==current.current)return
      const data:Project=JSON.parse(e.data)
      show(data);offline(false)
      if(!live(data))events.close()
    }
    events.onerror=()=>{if(events.readyState!==EventSource.CLOSED)offline(true)}
    return ()=>events.close()
  },[job?.id,active])
  useEffect(()=>{
    if(job){history.replaceState(null,'','#'+job.id);refresh()}
  },[job?.id,job?.status])
  useEffect(()=>{
    if(!active&&projects.some(live)){
      const timer=setInterval(refresh,6000)
      return ()=>clearInterval(timer)
    }
  },[active,projects])
  useEffect(()=>{if(note){const timer=setTimeout(()=>notify(''),5000);return ()=>clearTimeout(timer)}},[note])
  function home(){
    history.replaceState(null,'',location.pathname)
    current.current='';show(undefined);fail('');offline(false);refresh()
    if(innerWidth<=800)toggle(false)
  }
  function settings(next=false){fail('');after(next);open('settings')}
  function close(){open('');fail('')}
  function discard(){
    if(profile)api('discard/'+profile.id,{}).catch(()=>{})
    attach(undefined)
  }
  const picker=useNativePicker(!!device&&!job&&!modal&&!busy,fail,async choice=>{
    const result=await api<Profile>('desktop/import',choice)
    discard();attach(result)
  })
  function addFolders(files:File[]){
    const key=({file,folder}:TableFile)=>JSON.stringify([folder,file.name,file.size,'lastModified' in file?file.lastModified:0])
    const current=new Set(items.map(key))
    const added=tables(picked(files)).filter(item=>!current.has(key(item)))
    if(added.length)inspect([...items,...added])
    else fail('추가할 새 CSV나 XLSX 파일이 없어요.')
  }
  function inspect(input:TableFile[]){
    const files=tables(input)
    if(!files.length){fail('첨부할 CSV 또는 XLSX 파일이 없어요. 폴더 안의 파일을 확인해 주세요.');return}
    fail('')
    if(files.length===1&&!files[0].folder)return choose(files)
    review(files)
  }
  async function drop(data:DataTransfer){
    if(busy)return
    wait(true);fail('')
    try{await inspect(await dropped(data))}
    catch{fail('폴더를 읽지 못했어요. 폴더 첨부 버튼으로 다시 선택하세요.')}
    finally{wait(false)}
  }
  async function choose(files?:TableFile[]){
    if(busy)return
    wait(true);fail('')
    try{
      let result:Profile
      if(!files)result=await api<Profile>('upload?demo=true',{})
      else{
        const picked=files.map(item=>item.file)
        if(picked.every(file=>file instanceof File)){
          if(picked.reduce((sum,file)=>sum+file.size,0)>70_000_000)throw Error('합계가 70MB를 넘으면 데스크톱 앱에서 첨부하세요.')
          result=await api<Profile>('upload',upload(...picked))
        }else throw Error('선택 목록이 바뀌었어요. 다시 선택하세요.')
      }
      discard();attach(result);review([])
      if(!files)write(sample)
    }catch(e){setError(e)}finally{wait(false)}
  }
  function submit(){
    fail('')
    if(!profile){fail('분석할 파일이나 폴더를 첨부하세요. 예시 데이터로 시작할 수도 있어요.');return}
    if(!message.trim()){fail('이 자료로 해결하고 싶은 일을 한 줄로 적어주세요.');return}
    if(!profile.large&&!conn?.ready){settings(true);return}
    open('intake')
  }
  async function start(name:string,options:Options|LargeOptions,research_mode:ResearchMode='guided',prices:number[]=[]){
    if(!profile)return
    wait(true);fail('')
    try{
      const project=await api<Project>('projects',{name,options,research_mode,draft:profile.id,message,max_tokens:tokens,max_seconds:mins*60,consent:true,input_price:prices[0],output_price:prices[1]})
      close();attach(undefined);write('');current.current=project.id;show(project)
    }catch(e){setError(e)}finally{wait(false)}
  }
  async function retry(){
    if(!job)return
    try{const file=await api<Profile>('projects/'+job.id+'/retry',{})
      discard();attach(file);write(job.message);home()
    }catch(e){setError(e)}
  }
  return <div className="layout">
    {sidebar&&<><button className="veil" onClick={()=>toggle(false)} aria-label="메뉴 닫기"/>
    <nav>
      <div className="brand"><Mark/>AutoML<button className="icon" onClick={()=>toggle(false)} aria-label="목록 접기"><PanelLeft/></button></div>
      <button className="new" onClick={()=>{if(!job){discard();write('')}home()}}><Plus/>새 프로젝트</button>
      <div className="recent">최근 프로젝트</div>
      <div className="list">
        {projects.length===0&&<p>작업을 시작하면 여기에<br/>프로젝트가 저장돼요.</p>}
        {projects.map(p=><button key={p.id} className={p.id===job?.id?'selected':''} onClick={()=>load(p.id)}>
          {p.status==='running'?<LoaderCircle className="spin"/>:p.status==='failed'?<TriangleAlert/>:<MessageSquare/>}
          <span>{p.name}</span>{p.status==='waiting'&&<i aria-label="답변 대기"/>}
        </button>)}
      </div>
      {device&&<Hardware device={device}/>}
      <div className="bottom">
        <button onClick={()=>open('help')}><CircleHelp/>사용 가이드</button>
        <button onClick={()=>settings()}><Settings2/>연결 설정</button>
      </div>
    </nav></>}
    <main>
      <header>
        {!sidebar&&<button className="icon" onClick={()=>toggle(true)} aria-label="프로젝트 목록"><PanelLeft/></button>}
        <button className="crumb" onClick={home}>작업실</button><ChevronRight/><strong>{job?.name||'새 프로젝트'}</strong>
        <button className={'account '+(conn?.ready?'ok':'')} onClick={()=>settings()} disabled={!conn}>
          {conn?.ready?<><i/>{conn.provider==='openai'?'OpenAI API':'Codex CLI'}</>:<><KeyRound/>AI 연결</>}
        </button>
      </header>
      {(error&&modal!=='intake'&&!items.length||note||lost)&&<div className={'toast '+(error||lost?'bad':'')} role="status">
        {lost?'연결을 복구하고 있어요. AutoML이 실행 중인지 확인하세요.':error||note}
        <button className="icon" aria-label="알림 닫기" onClick={()=>{fail('');notify('');offline(false)}}><X/></button>
      </div>}
      {job?<Workspace key={job.id} job={job} reload={()=>load(job.id)} apply={show} retry={retry} desktop={!!device}/>:<section
        className={'home '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();hover(true)}} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))hover(false)}}
        onDrop={e=>{e.preventDefault();hover(false);if(!device)drop(e.dataTransfer)}}>
        <div className="welcome">
          <Trace/>
          <h1>무엇을 예측하고 싶으세요?</h1>
          <p>{profile?.large?'목표를 적고 보내기를 누르면 예측할 열과 평가 방법을 선택할 수 있어요.':'데이터를 첨부하고 고민을 들려주세요. AI가 모델을 만들고 성능을 검증해요.'}</p>
          {profile&&<FileInfo profile={profile} remove={discard}/>}
          <Composer text={message} change={write} disabled={busy||picker.busy||!conn} submit={submit}
            placeholder="예를 들어, 이번 달에 어떤 고객이 이탈할지 알고 싶어요.">
            {busy||picker.busy||!conn?<LoaderCircle className="spin"/>:device?<><button className="soft" onClick={()=>picker.pick('files')}><Paperclip/>{profile?'파일 변경':'파일 첨부'}</button>
              <button className="soft" onClick={()=>picker.pick('folder')}><FolderOpen/>폴더 첨부</button></>:<>
              <FilePicker multiple choose={files=>inspect(picked(files))} label={profile?'파일 변경':'파일 첨부'}/>
              <FolderPicker select={files=>inspect(picked(files))}/></>}
            {!profile?.large&&<Budget tokens={tokens} mins={mins} set={(t,m)=>{budget(t);duration(m)}}/>}
          </Composer>
          <div className="hints"><span>{device?'CSV, XLSX, TSV, Parquet, JSON, JSONL, CSV.GZ, ZIP · 끌어놓기 지원':'CSV, XLSX · 합계 70MB까지'}</span>
            <button disabled={busy} onClick={()=>choose()}><House/>주택 가격 예시로 시작<ChevronRight/></button></div>
          {(drag||picker.drag)&&<div className="drop">파일이나 폴더를 여기에 놓으세요</div>}
        </div>
        <div className="hintbottom">{profile?.large?'대용량 모드에서는 이 PC에서 학습하고, 원할 때만 AI 조언을 받아요.':'이 PC에 프로젝트가 저장되고, 상담과 연구에 연결한 AI 계정이 사용돼요.'}</div>
      </section>}
    </main>
    {picker.dialog}
    {!!items.length&&<TableSelection items={items} busy={busy} error={error} apply={choose} reset={()=>fail('')}
      addFolder={addFolders} close={()=>{review([]);fail('')}}/>}
    {modal==='help'&&<Help close={close} desktop={!!device}/>}
    {modal==='settings'&&conn&&<Settings conn={conn} close={close} update={c=>{
      configure(c);close();if(continueSetup&&c.ready)open('intake');else notify(c.note||'연결을 해제했어요.')
    }}/>}
    {modal==='intake'&&conn&&profile&&(profile.large?
      <LargeIntake profile={profile} conn={conn} start={start} close={close} busy={busy} error={error}/>:
      <Intake profile={profile} settings={conn} start={start} close={close} message={message} tokens={tokens}
        minutes={mins} busy={busy} error={error}/>)}
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
