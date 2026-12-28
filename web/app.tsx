import {NativeTrials} from './native-trials'
import {useState,useEffect,useRef,type ReactNode} from 'react'
import {createRoot} from 'react-dom/client'
import {Activity,ArrowDownToLine,ArrowUpRight,Check,ChevronRight,CircleHelp,FileCheck2,FileDown,
  Table2,KeyRound,LoaderCircle,MessageSquare,PanelLeft,Plus,Settings2,Square,Trash2,TriangleAlert,X,ChartNoAxesCombined,FolderOpen,Paperclip} from 'lucide-react'
import {api,consultationReply,effortName,live,watchProject,usageNote,modelName,isAssistedProject,providerLabel,evaluationGateNote,developmentDecision,modes,nice,outcomes,researchModes,sample,stageNames,upload,type Connection,type Profile,type Project,type ResearchMode,type Summary,type Desktop} from './api'
import {Budget,Composer,FileInfo,FilePicker,Help,Intake,Modal,ProjectEntry,Settings} from './controls'
import {dropped,FolderPicker,importProfile,picked,tables,UploadProgress,useNativePicker,type TableFile,type NativeSelection} from './folder'
import {Elapsed,Hardware,LegacyProgress} from './large'
import {FileChart,Turn} from './consultation'
import {CombinedEntry,RecoveryCheckpointStatus} from './combined'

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
function Tracker({job,stop}:{job:Project,stop:()=>void}){
  const {stages={},researching}=job.progress
  const design=stages.design_run
  const sources=job.public_research_summary
  const usage=usageNote(job)
  const assisted=isAssistedProject(job)
  return <aside className="tracker">
    <h3><Activity/>연구 현황</h3>
    {job.status==='recovering'&&<p role="status">저장된 작업을 복구하고 있어요.</p>}
    {Object.entries(stageNames).map(([id,name])=>{
      let s=stages[id]?.status
      if(!live(job)&&s==='running')s='failed'
      if(job.status==='recovering'&&s==='failed')s='running'
      if(id==='holdout'&&stages[id]?.evaluation_status==='skipped')s='skipped'
      return <div key={id} className={'step '+(s||'')}>
        {s==='completed'?<Check/>:s==='running'?<LoaderCircle className="spin"/>:s==='failed'?<X/>:<i/>}
        {id==='intake'&&researching?'데이터 구조 분석':name}{s==='skipped'?' · 미실시':''}
      </div>
    })}
    <div className="budget">
      {job.assessment_mode?<p className="well" role="status">{usage}</p>:assisted?<p className="well" role="status">역할 응답을 연결한 시험이에요. 실제 모델 사용량을 측정하지 않았어요.</p>:<>
        <div>{usage?'확인된 사용량':'누적 사용량'} <strong>{nice(job.tokens||0)} 토큰</strong></div>
        {usage&&<small role="status">{usage}</small>}
        {!usage&&job.max_tokens!=null&&<progress aria-label="토큰 사용량" max={job.max_tokens} value={job.tokens||0}/>}
        {!usage&&job.cost!=null&&<div>예상 비용 (할인 전) <span>{job.cost.toFixed(3)} USD</span></div>}
      </>}
      <div>연구 방식 <span>{researchModes[job.research_mode??'legacy'].name}</span></div>
      {job.public_research!=null&&<div>추가 공개 자료 <span>{job.public_research?'조사 허용':'외부 조회 없음'}</span></div>}
      {job.public_research&&sources&&<>
        <div>공개 문헌 <span>{sources.status==='unavailable'?'조회 실패':
          sources.status==='skipped'||sources.status==='rejected'?'조회 안 함':nice(sources.papers)+'건 조회'}</span></div>
        <div>연결한 공개 자료 <span>표 {nice(sources.joined)}개</span></div>
        {sources.blocked>0&&<div>보류한 자료 <span>{nice(sources.blocked)}건</span></div>}
      </>}
      {job.effort!=null&&<div>추론 강도 <span>{effortName(job.effort)}</span></div>}
      {!job.assessment_mode&&<div>토큰 한도 <span>{job.max_tokens==null?'자동 · 상한 없음':nice(job.max_tokens)}</span></div>}
      <div>작업 시간 한도 <span>{job.max_seconds==null?'상한 없음':nice(job.max_seconds/60)+'분'}</span></div>
      <div>{job.waited_seconds==null?'경과 시간':job.waiting_since?'작업 시간 (대기 중)':'사용한 작업 시간'} <Elapsed job={job}/></div>
      {design?.turns!=null&&<div>모델 연구 <span>{design.turns}회</span></div>}
      {design?.screen_attempts!=null&&<div>빠른 실험 <span>{design.screen_attempts}개</span></div>}
      {design?.candidate_attempts!=null&&<div>전체 실험 <span>{design.candidate_attempts}개</span></div>}
      {!!job.recoveries&&<div>자동 복구 시도 <span>{job.recoveries}회</span></div>}
      <small>{!assisted&&<>{modelName(job.model)} · </>}{providerLabel(job.provider)}</small>
    </div>
    {live(job)&&<button className="plain danger" onClick={stop}><Square/>작업 중단</button>}
  </aside>
}

function Retry({retry,resume,finish,busy,review,design}:{retry:()=>void,resume?:()=>void,finish?:()=>void,busy:boolean,review:boolean,design?:boolean}){
  return <div className="row wrap">
    {resume&&<button className="primary" disabled={busy} onClick={resume}>{design?'저장된 실험부터 이어서 연구':review?'기존 계획으로 연구 재검토':'상담 이어서 진행'}</button>}
    {finish&&<button className="soft" disabled={busy} onClick={finish}>남은 추가 비교 없이 최종 평가</button>}
    <button className="soft" disabled={busy} onClick={retry}>이 파일로 다시 준비</button>
    {finish&&<small>최종 평가를 선택하면 완료된 실험만으로 후보를 선정해요. 검증 기준을 통과하면 독립 평가 후 보고서를 작성해요.</small>}
    <small>{design?'검증이 끝난 후보와 탐색 결과를 복원해요. 중간에 끊긴 실험은 미완료로 남고, 사용량은 누적돼요. 추가 AI 사용료가 발생할 수 있어요.':
      review?'수락한 계획으로 자료 검토부터 다시 시작해요. 이전 실행 기록은 보관하고 사용량은 누적돼요. 추가 AI 사용료가 발생할 수 있어요.':
      resume?'이어서 진행하면 저장된 답변과 기존 한도를 그대로 사용해요. 추가 AI 사용료가 발생할 수 있어요.':
      '새 의뢰로 준비해요. 상담을 시작하면 새 예산이 적용되고 사용료가 발생할 수 있어요.'}</small></div>
}

function Results({job,reload,desktop,recovery}:{job:Project,reload:()=>void,desktop:boolean,recovery:ReactNode}){
  const base='projects/'+job.id
  const url='/api/'+base+'/files/'
  const result=job.large_result
  const fixture=job.assessment_mode===true&&job.fixture_only===true
  const predictionAvailable=job.assessment_mode===true
    ?job.assessment_verified===true&&job.assessment_prediction_available===true&&(fixture?job.fixture_prediction_available===true:job.official_evaluation===true&&job.can_predict===true)
    :job.can_predict
  const bundle=job.assessment_source_kind==='static-lookup-bundle'
  const nativePrediction=desktop&&!job.assessment_mode
  const formats=job.assessment_mode?job.report_formats??[]:null
  const devReport=job.status==='development_report_completed'&&job.development_report_verified===true
    &&job.assessment_verified===false&&job.official_evaluation===false
    &&!!job.development_action&&formats?.includes('development_report')&&formats.includes('development_markdown')
  const htmlReport=devReport?'development_report':'report'
  const markdownReport=devReport?'development_markdown':'markdown'
  const actualAssessment=job.assessment_mode&&job.assessment_verified&&job.assessment_result&&(fixture||job.official_evaluation===true)?job.assessment_result:undefined
  const score=actualAssessment?{score:actualAssessment.score,primary_metric:actualAssessment.metric_id,baseline_score:actualAssessment.baseline_score??undefined}:result?{...result,primary_metric:result.metric}:
    job.progress.holdout?.status==='OFFICIAL_HOLDOUT_SCORED'?job.progress.holdout:undefined
  const gateNote=evaluationGateNote(job)
  const reduction=score?.score!=null&&score.baseline_score&&score.baseline_score>0&&
    (result||['mae','rmse','avg_decision_cost','asymmetric_cost'].includes(score.primary_metric||''))?
    (1-score.score/score.baseline_score)*100:null
  const [busy,wait]=useState(false)
  const [notice,notify]=useState('')
  const [error,fail]=useState('')
  const [printing,setPrinting]=useState(false)
  const [pdfError,setPdfError]=useState('')
  async function useCurrent(review:boolean){
    if(busy)return
    wait(true);notify('');fail('')
    try{
      if(review){
        await api(base+'/review-prediction',{})
      }else{
        const r=await api<{date:string,rows:number}>(base+'/predict-current',{})
        notify(r.date+' 기준 '+nice(r.rows)+'건을 예측했어요. 아래에서 결과를 받으세요.')
      }
      reload()
    }catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  async function downloadPdf(){
    setPrinting(true);setPdfError('')
    try{
      await api(base+'/pdf',{})
      window.location.assign(url+'pdf')
    }catch(e){setPdfError((e as Error).message)}finally{setPrinting(false)}
  }
  async function predict(choice:NativeSelection|File,retained=false){
    notify('');fail('')
    const native=!(choice instanceof File)
    const r=await api<{rows:number,actions?:number}>(base+(bundle?(retained?'/predict-bundle-fact':'/predict-bundle'):native?'/desktop-predict':'/predict'),native?choice:upload(choice))
    notify(nice(r.rows)+'건을 예측했어요.'+(r.actions!=null?' 이 중 '+nice(r.actions)+'건이 검토 대상입니다.':''))
    reload()
  }
  const picker=useNativePicker(nativePrediction&&predictionAvailable,fail,predict,true)
  async function browserPredict(files:File[],retained=false){
    if(busy)return
    if(files.length!==1){fail('예측할 파일 하나를 선택하세요.');return}
    wait(true)
    try{await predict(files[0],retained)}catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  return <div className="results">
    <small className="eyebrow"><FileCheck2/>{result?'학습 결과':'연구 결과'}</small>
    {devReport?<><h1>개발 자료 비교 보고서</h1>
      <p>{developmentDecision[job.development_action!]} 최종 독립 평가와 새 데이터 예측은 하지 않았어요.</p>
    </>:fixture?<h1>합성 자료 평가 · 연결 검증</h1>:actualAssessment?<h1>앱 독립 평가 결과</h1>:result?<><h1>{result.target} 예측 결과</h1>
      <p>{result.model} · {result.device==='cuda'?'GPU (CUDA)':result.device.toUpperCase()} · 학습 {nice(result.train_rows)}행 · 평가 {nice(result.holdout_rows)}행 · <Elapsed job={job}/></p>
      {!job.can_predict&&<p className="well">비교 기준을 넘지 못해 새 데이터 예측은 보류했어요.</p>}
      {job.advice&&<details className="terms"><summary>AI 조언 보기</summary><p className="prose">{job.advice}</p></details>}
    </>:<h1>{job.reference_only?'독립 평가를 통과해 참고용 예측을 할 수 있어요.':
      job.can_resume&&job.status==='completed'?'연구 보류 사유를 기존 자료로 다시 검토할 수 있어요.':
      outcomes[job.progress.status||'']||(job.status==='failed'?outcomes.failed:'분석 결과를 확인하세요.')}</h1>}
    {job.error&&<p role="alert">{job.error}</p>}
    {(job.status==='failed'||job.status==='cancelled'||job.can_resume)&&<section className="retry">{recovery}</section>}
    {isAssistedProject(job)&&<p className="well">{providerLabel(job.provider)}</p>}
    {fixture&&<p className="well">합성 자료로 확인한 연결 검증입니다. 실데이터 공식 평가 또는 배포 결과가 아닙니다.</p>}
    {actualAssessment&&!fixture&&<p className="well">평가 자료 {nice(actualAssessment.rows)}행 · {actualAssessment.passed===null?'최종 점수 기록 · 배포 판정 아님':actualAssessment.passed?'합의 기준 통과':'합의 기준 미통과'} · 실제 제공자 사용량 미확인</p>}
    {gateNote&&<p className="well" role="status">{gateNote}</p>}
    {score?.score!=null&&<div className="scores"><div>{fixture?'합성 평가':'최종 독립 평가'} · {metric(score.primary_metric)}<b>{nice(score.score)}</b></div>
      {score.baseline_score!=null&&<div>같은 조건의 비교 규칙<b>{nice(score.baseline_score)}</b></div>}
      {reduction!=null&&Math.abs(reduction)>=0.05&&<div>규칙 대비 {reduction>0?'감소':'증가'}<b className={reduction>0?'gain':''}>{Math.abs(reduction).toFixed(1)}%</b></div>}</div>}
    <RecoveryCheckpointStatus view={job}/>
    {job.native_loop_version==='studio-native-research-loop.v2'&&<NativeTrials rows={job.native_experiments||[]}/>}
    {bundle&&job.assessment_verified&&<p className="well">{job.lookup_feature_selected?'동결 모델의 참조표 입력: '+job.selected_features?.filter(x=>x.source==='lookup').map(x=>x.feature+' ('+x.member+' / '+x.column+')').join(', '):'결합은 수행했지만 동결 모델은 사실표의 특성만 사용합니다.'}</p>}
    {job.assessment_source_kind==='full-predictor-equivalence'&&<p className="well">전체 입력 튜플이 겹치지 않는 평가입니다. 개체·시간·통계적 독립성을 입증하지 않습니다.</p>}
    {job.assessment_source_kind==='retrospective-archive-derived'&&
      <p className="well">회고적 같은 기간의 자료 관계 검증입니다. 미래 예측 또는 실시간 특성 이용 가능성을 증명하지 않아요.</p>}
    {job.assessment_verified&&job.assessment_source_kind==='combined-source-derived'&&job.assessment_source_rows&&
      <p className="well">단일 원본 분할 · 전체 {nice(job.assessment_source_rows.full)}행 · 개발 {nice(job.assessment_source_rows.development)}행 · 독립평가 {nice(job.assessment_source_rows.outer_holdout)}행</p>}
    <div className="row wrap">
      {(!formats||formats.includes('pdf'))&&<button className="primary" onClick={downloadPdf} disabled={printing}>
        {printing?<><LoaderCircle className="spin"/>PDF 준비 중</>:<><ArrowDownToLine/>PDF 보고서 받기</>}</button>}
      <a className="soft" href={url+htmlReport}><ArrowDownToLine/>HTML 받기</a>
      <a className="soft" href={url+htmlReport+'?inline=true'} target="_blank" rel="noreferrer">새 창에서 보기<ArrowUpRight/></a>
      {!result&&(!formats||formats.includes(markdownReport))&&<a className="plain" href={url+markdownReport}>텍스트 파일</a>}</div>
    {pdfError&&<p role="alert">{pdfError}</p>}
    {!job.assessment_mode&&job.can_review_prediction&&<section className="predict">
      <h3>현재 자료로 예측할 수 있는지 확인해 보세요</h3>
      <p>온톨로지 AI가 기존 조건과 입력 항목을 검토해요. 재학습이나 재평가는 하지 않으며 AI 사용료가 발생할 수 있어요.</p>
      <button className="primary" disabled={busy} onClick={()=>useCurrent(true)}>{busy?'검토 중…':'예측 가능 범위 확인'}</button>
      {error&&<p role="alert">{error}</p>}
    </section>}
    {job.prediction_guidance&&!predictionAvailable&&<p className="well">{job.prediction_guidance}</p>}
    {predictionAvailable&&<section className={'predict'+(picker.drag?' drag':'')}
      onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(!nativePrediction)browserPredict(Array.from(e.dataTransfer.files))}}>
      {job.reference_only&&<><h3>참고용 예측</h3>
        <p>{job.prediction_guidance} 업무에 반영하기 전에는 보고서의 확인 사항을 점검하세요.</p></>}
      {!job.assessment_mode&&job.can_forecast&&<><button className="primary" disabled={busy||picker.busy} onClick={()=>useCurrent(false)}>
        {busy?'예측 중…':'합의한 기간으로 예측'}</button>
        <p>마지막 기록일에 자료가 있는 대상에 대해 검증한 관측 주기만큼 앞을 예측해요.</p></>}
      <h3>새 데이터로 예측</h3>
      <p>{bundle?'보고서에 표시된 원래 파일 이름과 폴더 구조를 유지해, 타깃 없는 새 사실표 CSV와 같은 판본의 참조표 원본을 ZIP 하나로 올려 주세요. 결과는 새 사실표의 행 순서와 같습니다.':job.assessment_mode?'입력 양식에 맞춘 타깃 없는 CSV 파일을 선택하세요. 고정된 동일 모델로 예측해요.':nativePrediction?'입력 양식에 맞춘 파일이나 폴더를 끌어 놓거나 선택하세요.':'입력 양식에 맞춘 CSV나 XLSX를 이곳에 끌어 놓거나 선택하세요.'}</p>
      <div className="row wrap">{busy||picker.busy?<LoaderCircle className="spin"/>:nativePrediction?<><button className="primary" onClick={()=>picker.pick('files')}><Paperclip/>예측할 파일 선택</button>
        <button className="soft" onClick={()=>picker.pick('folder')}><FolderOpen/>폴더 선택</button></>:<FilePicker label={bundle?"예측할 ZIP 선택":"예측할 파일 선택"} accept={bundle?".zip":undefined} choose={browserPredict} filled/>}
      {(!formats||formats.includes('template'))&&<a className="plain" href={url+'template'}><FileDown/>{bundle?"새 사실표 CSV 양식":"입력 양식 받기"}</a>}</div>
      {bundle&&job.retained_reference_available&&<><p>참조표 원본은 앱에도 그대로 보관되어 있어요. 새 사실표 CSV만 선택하면 같은 참조표와 결합합니다.</p>
        {!busy&&<FilePicker label="새 사실표만 선택" accept=".csv" choose={files=>browserPredict(files,true)}/>}</>}
      {picker.dialog}
      {notice&&<p role="status">{notice}</p>}{error&&<p role="alert">{error}</p>}
      {job.predictions.map(p=><a className="history" href={url+p.id} key={p.id}><FileDown/>{job.reference_only?'참고용 ':''}예측 결과 CSV<span>{new Date(p.created*1000).toLocaleString('ko-KR')}</span></a>)}
    </section>}
    <iframe key={job.prediction_guidance} title={devReport?'개발 자료 비교 보고서':'분석 보고서'} sandbox="allow-downloads" src={url+htmlReport+'?inline=true'}/>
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
      <div><strong>{t.number}. {t.family}</strong><small>{t.development_measured?(t.measurement_kind==='baseline'?'기준 규칙 개발 점수 · 공식 평가 미실시':'개발 점수 측정 · 공식 평가 미실시'):t.incomplete_check?'시간·자원 제한으로 검증 미완료':t.selected?'선정한 후보':t.qualified?'개발 기준 통과':'개발 기준 미충족'}</small>{t.development_measured&&t.measurement_kind!=='baseline'&&<small>학습 손실 {t.training_objective?({'mse':'제곱오차 (mse)','mae':'절대오차 (mae)','logloss':'로그 손실 (logloss)'}[t.training_objective]):'미기록'} · 입력 {t.feature_count}개 · {Object.entries(t.parameters||{}).map(([k,v])=>`${k}=${v}`).join(', ')||'기본 파라미터'}</small>}</div>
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
    const payload=consultationReply(job,text)
    if(busy||!payload)return
    wait(true);fail('')
    try{
      await api(base+'/reply',payload)
      write('');reload()
    }catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  async function resume(skipComparisons=false){
    if(busy||job.can_resume!==true)return
    wait(true);fail('')
    try{
      const resumed=await api<Project>(base+'/resume'+(skipComparisons?'?skip_remaining_comparisons=true':''),{})
      select('chat');apply(resumed)
    }catch(e){fail((e as Error).message)}finally{wait(false)}
  }
  const recovery=<>{!job.assessment_mode&&<Retry retry={retry} busy={busy} review={job.resume_research??(job.status==='completed'&&!!job.can_resume)}
    design={job.resume_design} resume={job.can_resume?()=>resume():undefined}
    finish={job.can_skip_comparisons?()=>resume(true):undefined}/>}
    {tab==='report'&&error&&<p role="alert">{error}</p>}</>
  const confirm=cancel&&<Modal title="작업을 중단할까요?" close={()=>ask(false)}><p>{job.large?'현재 학습을 멈춥니다. 같은 자료로 다시 시작할 수 있어요.':'상담과 연구가 멈춥니다. 이미 처리한 AI 요청에는 비용이 발생할 수 있어요.'}</p>
    <div className="buttons"><button className="plain" onClick={()=>ask(false)}>계속 진행</button>
      <button className="primary" onClick={async()=>{ask(false);try{apply(await api<Project>(base+'/cancel',{}))}catch(e){fail((e as Error).message)}}}>중단하기</button></div></Modal>
  if(job.large)return <div className="mainpane">
    {job.report?<Results job={job} reload={reload} desktop={desktop} recovery={recovery}/>:<LegacyProgress job={job} stop={()=>ask(true)} retry={retry}/>}
    {error&&<p role="alert">{error}</p>}{confirm}</div>
  const current=Object.keys(job.progress.stages||{}).pop()
  const studying=current!=='intake'||job.progress.researching
  const active=job.status==='waiting'
  const replyReady=!!consultationReply(job,'검토')
  const firstReply=job.messages.findIndex(m=>m.role==='assistant')
  const working=job.status==='recovering'?'작업이 중단돼 저장된 단계부터 자동으로 복구하고 있어요.':
    job.reviewing?'AI가 자료의 용도와 함께 쓸 표를 살펴보고 있어요.':
    !current?'분석에 쓸 자료를 준비하고 있어요.':
    job.progress.rechecking?'자료를 직접 확인한 결과로 가능한 실험을 다시 검토하고 있어요.':
    studying?(job.progress.researching&&current==='intake'?'데이터 구조 분석':stageNames[current])+' 진행 중':'상담 내용을 검토하고 있어요.'
  const footer=<div className="workfooter">
    {active&&job.offer&&<div className="decide row wrap"><button className="primary" disabled={busy||!replyReady} onClick={()=>reply(job.assessment_mode?'수락합니다':'수락')}><Check/>계획 수락</button>
      <button className="soft" disabled={busy||!replyReady} onClick={()=>reply('원안 유지')}>원안 유지</button>
      <button className="plain" disabled={busy||!replyReady} onClick={()=>reply('거절')}>거절</button>
      <small>수락하면 추가 질문 없이 진행해요.</small></div>}
    {active&&<Composer text={answer} change={write} submit={()=>reply(answer)} disabled={busy||!answer.trim()||!replyReady}
      placeholder={job.offer?'바꾸고 싶은 조건이 있으면 적어주세요.':'답변을 입력하세요.'}><small>Shift + Enter로 줄바꿈</small></Composer>}
    {active&&!replyReady&&<small role="status">표시된 상담 내용을 확인하는 중이에요.</small>}
    {live(job)&&!active&&<div className="thinking" role="status"><LoaderCircle className="spin"/>{working}</div>}
    {!live(job)&&<div className="done">
      {job.error&&<p role="alert">{job.error}</p>}
      {job.report?<><button className="primary" onClick={()=>select('report')}><FileCheck2/>보고서 확인</button>
        {job.can_resume&&recovery}</>:
        job.status==='completed'?<p>{outcomes[job.progress.status||'']||'상담이 끝났습니다.'}</p>:recovery}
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
    <div className="mainpane">{tab==='report'?<Results job={job} reload={reload} desktop={desktop} recovery={recovery}/>:tab==='trials'?<Experiments job={job}/>:<>
      <div className="scroll"><div className="thread">
        {(job.study_mode==='full_predictor_tuple_equivalence'||job.study_mode==='static_lookup_bundle'||job.study_mode==='native_research_loop')?<section className="well">
          <strong>{job.filename}</strong><p>원본 행은 평가자가 보관합니다. 앱의 승인된 입력 설명만 표시합니다.</p><RecoveryCheckpointStatus view={job}/>
          {job.status==='research_stopped'&&<p>연구 역할이 {job.assessment_status==='reported'?'개발 결과 보고를 선택':'진행을 보류'}했습니다. 검증된 최종 보고서나 저장 모델 예측은 없습니다.</p>}
        </section>:<FileInfo profile={job.source_profile??{...job.profile,filename:job.filename}}/>}
        {job.messages.map((m,i)=><div key={i} className={m.role} ref={i===job.messages.length-1?last:null}>
          {m.role==='user'?m.text:<><div className="author"><Mark/>AutoML</div>
            <Turn text={m.text} coverage={job.coverage}/>
            {i===firstReply&&<FileChart job={job}/>}</>}</div>)}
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
  const [modal,open]=useState<string|Summary>('')
  const removing=typeof modal==='string'?undefined:modal
  const [busy,wait]=useState(false)
  const [error,fail]=useState('')
  const [note,notify]=useState('')
  const [sidebar,toggle]=useState(innerWidth>800)
  const [message,write]=useState('')
  const [profile,attach]=useState<Profile>()
  const inspectionOnly=!!profile?.local_parquet_inspection
  const [items,review]=useState<TableFile[]>([])
  const [percent,setPercent]=useState<number>()
  const [device,detect]=useState<Desktop>()
  const [tokens,budget]=useState<number|null>(null)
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
    return watchProject(id,data=>{if(id===current.current)show(data)},lost=>{
      if(id===current.current)offline(lost)
    })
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
  useEffect(()=>{
    if(percent!==100)return
    const timer=setTimeout(()=>setPercent(undefined),650)
    return ()=>clearTimeout(timer)
  },[percent])
  function home(){
    history.replaceState(null,'',location.pathname)
    current.current='';show(undefined);fail('');offline(false);refresh()
    if(innerWidth<=800)toggle(false)
  }
  async function settings(next=false){
    if(busy)return
    fail('');wait(true)
    try{
      const current=await api<Connection>('settings')
      configure(current);after(next);open(next&&current.ready?'intake':'settings')
    }catch(e){setError(e)}finally{wait(false)}
  }
  function close(){open('');fail('')}
  function discard(){
    if(profile)api('discard/'+profile.id,{}).catch(()=>{})
    picker.clear();review([]);attach(undefined)
  }
  const picker=useNativePicker(!!device&&!job&&!modal&&!busy,fail,async choice=>{
    const result=await importProfile('desktop/import',choice,setPercent)
    discard();attach(result)
  })
  function inspect(input:TableFile[],add=false){
    const files=tables(input)
    if(!files.length){fail('첨부할 CSV 또는 XLSX 파일이 없어요. 폴더 안의 파일을 확인해 주세요.');return}
    if(!add||!items.length)return choose(files)
    const key=({file,folder}:TableFile)=>JSON.stringify([folder,file.name,file.size,'lastModified' in file?file.lastModified:0])
    const current=new Set(items.map(key))
    const added=files.filter(item=>!current.has(key(item)))
    if(added.length)return choose([...items,...added])
    else fail('추가할 새 CSV나 XLSX 파일이 없어요.')
  }
  async function drop(data:DataTransfer){
    if(busy)return
    wait(true);fail('')
    try{await inspect(await dropped(data),true)}
    catch{fail('폴더를 읽지 못했어요. 폴더 첨부 버튼으로 다시 선택하세요.')}
    finally{wait(false)}
  }
  async function choose(files?:TableFile[]){
    if(busy)return
    wait(true);fail('')
    try{
      let result:Profile
      if(!files)result=await importProfile('upload?demo=true',{},setPercent)
      else{
        const picked=files.map(item=>item.file)
        if(picked.every(file=>file instanceof File)){
          if(picked.length>1000)throw Error('한 번에 1,000개까지 첨부할 수 있어요.')
          if(picked.reduce((sum,file)=>sum+file.size,0)>70_000_000)throw Error('합계가 70MB를 넘으면 데스크톱 앱에서 첨부하세요.')
          result=await importProfile('upload',upload(...picked),setPercent)
        }else throw Error('선택 목록이 바뀌었어요. 다시 선택하세요.')
      }
      discard();attach(result);review(files||[])
      if(!files)write(sample)
    }catch(e){setError(e)}finally{wait(false)}
  }
  function submit(){
    if(inspectionOnly)return
    fail('')
    if(!profile){fail('분석할 파일이나 폴더를 첨부하세요. 예시 데이터로 시작할 수도 있어요.');return}
    if(!message.trim())write('상담시작')
    settings(true)
  }
  async function start(name:string,research_mode:ResearchMode,prices:number[],public_research:boolean){
    if(!profile||inspectionOnly)return
    wait(true);fail('')
    try{
      const project=await api<Project>('projects',{name,research_mode,public_research,draft:profile.id,message,max_tokens:tokens,max_seconds:mins==null?null:mins*60,consent:true,input_price:prices[0],output_price:prices[1]})
      close();picker.clear();review([]);attach(undefined);write('');current.current=project.id;show(project)
    }catch(e){setError(e)}finally{wait(false)}
  }
  async function retry(){
    if(!job||busy)return
    wait(true)
    try{const file=await api<Profile>('projects/'+job.id+'/retry',{})
      const replies=job.status==='failed'&&job.progress.stages?.intake?.status==='failed'
        ?job.messages.filter(m=>m.role==='user').slice(1).map(m=>m.text.trim())
          .filter(t=>t&&!/^(수락|거절|동의)(합니다)?$|^원안 유지$/.test(t)):[]
      discard();attach(file)
      write(replies.length?[job.message,'','이전 상담에서 제가 답한 내용입니다. 새 계획은 다시 확인해 주세요.',...replies].join('\n'):job.message)
      home()
      if(replies.length)notify('이전 답변을 초안에 담았어요. 내용을 확인하고 수정한 뒤 보내세요.')
    }catch(e){setError(e)}finally{wait(false)}
  }
  async function deleteProject(project:Summary){
    if(busy||live(project))return
    fail('');wait(true)
    try{
      await api('projects/'+project.id+'/delete',{})
      close()
      if(project.id===current.current||project.id===job?.id)home()
      else refresh()
      notify('프로젝트를 삭제했어요.')
    }catch(e){setError(e)}finally{wait(false)}
  }
  return <div className="layout">
    {sidebar&&<><button className="veil" onClick={()=>toggle(false)} aria-label="메뉴 닫기"/>
    <nav>
      <div className="brand"><Mark/>AutoML<button className="icon" onClick={()=>toggle(false)} aria-label="목록 접기"><PanelLeft/></button></div>
      <button className="new" onClick={()=>{if(!job){discard();write('')}home()}}><Plus/>새 프로젝트</button>
      <div className="recent">최근 프로젝트</div>
      <div className="list">
        {projects.length===0&&<p>작업을 시작하면 여기에<br/>프로젝트가 저장돼요.</p>}
        {projects.map(p=><div className="project-row" key={p.id}>
          <button className={p.id===job?.id?'selected':''} onClick={()=>load(p.id)} title={p.name}>
            {p.status==='recovering'?<LoaderCircle className="spin" aria-label="자동 복구 중"/>:p.status==='running'?<LoaderCircle className="spin"/>:p.status==='failed'?<TriangleAlert/>:<MessageSquare/>}
            <span>{p.name}</span>{p.status==='waiting'&&<i aria-label="답변 대기"/>}
          </button>
          <button className="remove-project" aria-label={p.name+' 삭제'} title="프로젝트 삭제"
            disabled={busy||picker.busy} onClick={()=>{fail('');open(p)}}><Trash2/></button>
        </div>)}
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
      {(error&&modal!=='intake'&&!removing||note||lost)&&<div className={'toast '+(error||lost?'bad':'')} role="status">
        {lost?'연결을 복구하고 있어요. AutoML이 실행 중인지 확인하세요.':error||note}
        <button className="icon" aria-label="알림 닫기" onClick={()=>{fail('');notify('');offline(false)}}><X/></button>
      </div>}
      {job?<Workspace key={job.id} job={job} reload={()=>load(job.id)} apply={j=>{if(current.current===j.id)show(j)}} retry={retry} desktop={!!device}/>:<section
        className={'home '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();hover(true)}} onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))hover(false)}}
        onDrop={e=>{e.preventDefault();hover(false);if(!device)drop(e.dataTransfer)}}>
        <div className="welcome">
          <Trace/>
          <ProjectEntry profile={profile} replace={()=>picker.pick('files')} remove={discard} busy={busy||picker.busy}>
            <h1>무엇을 예측하고 싶으세요?</h1>
            <p>파일이나 폴더를 첨부하면 상담에서 AI가 표를 자동으로 분류해요.</p>
            {percent!==undefined?<UploadProgress percent={percent}/>:profile&&<FileInfo profile={profile} remove={discard}/>}
            <Composer text={message} change={write} disabled={busy||picker.busy||!conn} submit={submit}
              placeholder={profile?'바로 보내도 돼요. 원하는 분석이 있다면 적어주세요.':'어떤 결정을 내리는 데 도움이 필요하세요?'}>
              {busy||picker.busy||!conn?<LoaderCircle className="spin"/>:device?<><button className="soft" onClick={()=>picker.pick('files')}><Paperclip/>{profile?'파일 변경':'파일 첨부'}</button>
                <button className="soft" onClick={()=>picker.pick('folder')}><FolderOpen/>{picker.canAdd?'폴더 추가':'폴더 첨부'}</button>
                <button type="button" className="soft" onClick={()=>picker.pick('inspect_parquet')}><FileCheck2/>큰 Parquet 확인만</button></>:<>
                <FilePicker multiple choose={files=>inspect(picked(files))} label={profile?'파일 변경':'파일 첨부'}/>
                <FolderPicker add={!!items.length} select={files=>inspect(picked(files),true)}/></>}
              <Budget tokens={tokens} mins={mins} set={(t,m)=>{budget(t);duration(m)}}/>
            </Composer>
            <div className="hints"><span>{device?'CSV, XLSX, TSV, Parquet, JSON, JSONL, CSV.GZ, ZIP · 끌어놓기 지원':'CSV, XLSX · 합계 70MB까지'}</span>
              <button disabled={busy||picker.busy} onClick={()=>choose()}><Table2/>예시 자료로 시작<ChevronRight/></button></div>
          </ProjectEntry>
          {!!conn&&<><CombinedEntry disabled={busy||picker.busy||!!profile} onProject={load}/>
            <CombinedEntry kind="archive" disabled={busy||picker.busy||!!profile} onProject={load}/><CombinedEntry kind="equivalence" disabled={busy||picker.busy||!!profile} onProject={load}/><CombinedEntry kind="bundle" disabled={busy||picker.busy||!!profile} onProject={load}/><CombinedEntry kind="native-loop" disabled={busy||picker.busy||!!profile} onProject={load}/></>}
          {(drag||picker.drag)&&<div className="drop">파일이나 폴더를 여기에 놓으세요</div>}
        </div>
        {!inspectionOnly&&<div className="hintbottom">이 PC에 프로젝트가 저장되고, 상담과 연구에 연결한 AI 계정이 사용돼요.</div>}
      </section>}
    </main>
    {modal==='help'&&<Help close={close} desktop={!!device}/>}
    {removing&&<Modal title={live(removing)?'진행 중인 프로젝트예요':'프로젝트를 삭제할까요?'} close={()=>{if(!busy)close()}}>
      <div className="prose"><strong>{removing.name}</strong><small>{new Date(removing.created*1000).toLocaleString('ko-KR')} 시작</small></div>
      {live(removing)?<>
        <p>상담이나 연구를 마치거나 중단한 뒤 삭제할 수 있어요.</p>
        <div className="buttons"><button className="plain" onClick={close}>취소</button>
          <button className="soft" onClick={()=>{close();load(removing.id)}}>프로젝트 열기</button></div>
      </>:<>
        <p>이 PC에 저장된 이 프로젝트의 첨부 파일 사본, 상담 기록, 연구 결과를 모두 삭제해요. 원본 파일은 그대로 남아요. 삭제한 프로젝트는 복구할 수 없어요.</p>
        {error&&<p role="alert">{error}</p>}
        <div className="buttons"><button className="plain" disabled={busy} onClick={close}>취소</button>
          <button className="primary confirm-delete" disabled={busy} onClick={()=>deleteProject(removing)}>
            {busy?<LoaderCircle className="spin"/>:<Trash2/>}{busy?'삭제 중':'프로젝트 삭제'}
          </button></div>
      </>}
    </Modal>}
    {modal==='settings'&&conn&&<Settings conn={conn} close={close} update={c=>{
      configure(c);close();if(continueSetup&&c.ready&&!inspectionOnly)open('intake');else notify(c.note||'연결을 해제했어요.')
    }}/>}
    {modal==='intake'&&conn&&profile&&!inspectionOnly&&
      <Intake profile={profile} settings={conn} start={start} close={close} message={message} tokens={tokens}
        minutes={mins} busy={busy} error={error}/>}
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>)
