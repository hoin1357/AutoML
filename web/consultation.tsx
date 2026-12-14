import {useState} from 'react'
import {ArrowRight,ChartBar,Table2} from 'lucide-react'
import {nice,type Project} from './api'

function Bar({fraction}:{fraction:number}){
  return <span className="chat-bar" aria-hidden><i style={{width:fraction*100+'%'}}/></span>
}

export function FileChart({job}:{job:Project}){
  const [expanded,toggle]=useState(false)
  const tables=job.source_profile?.tables,roles=job.review?.roles
  if(!tables||!roles||roles.length!==tables.length)return null
  const max=Math.max(1,...tables.map(t=>t.rows))
  const files=tables.map((t,i)=>({i,rows:t.rows,used:job.selected_indices?.includes(i)}))
  files.sort((a,b)=>Number(!!b.used)-Number(!!a.used))
  return <div className="chat-visual files-chart">
    <div className="chart-title"><Table2/>현재 자료 분류<small>표 {files.length}개</small></div>
    <table aria-label="파일별 용도와 행 수">
      <thead><tr><th>파일</th><th>용도</th><th>행 수</th></tr></thead>
      <tbody>{(expanded?files:files.slice(0,4)).map(({i,rows,used})=><tr key={i}>
        <th scope="row"><span>{i+1}.</span> {job.source_profile?.files?.[i]}</th>
        <td>{roles[i]}{used&&<b>사용</b>}</td>
        <td>{nice(rows)}<Bar fraction={rows/max}/></td>
      </tr>)}</tbody>
    </table>
    {files.length>4&&<button type="button" aria-expanded={expanded} onClick={()=>toggle(!expanded)}>
      {expanded?'접기':'나머지 '+(files.length-4)+'개 보기'}</button>}
  </div>
}

type Coverage=NonNullable<Project['coverage']>
function CoverageChart({data}:{data:Coverage}){
  const {rows,columns,missing}=data
  const percent=(rate:number)=>rate<0.0001?'<0.01':rate>0.9999&&rate<1?'>99.99':nice(Math.round(rate*10000)/100)
  return <div className="chat-visual coverage-chart">
    <div className="chart-title"><ChartBar/>입력 자료의 빈칸<small>평가용 자료를 제외한 {nice(rows)}행 기준</small></div>
    <div className="coverage-labels">
      <span>모두 채워진 항목 <b>{nice(columns-missing.length)}개</b></span>
      <span>빈칸이 있는 항목 <b>{nice(missing.length)}개</b></span>
    </div>
    <Bar fraction={(columns-missing.length)/columns}/>
    {!!missing.length&&<details><summary>항목별 빈칸 비율 보기</summary>
      {missing.map(({name,rate})=><div key={name} className="rate">
        <span>{name}</span><Bar fraction={rate}/><b>{percent(rate)}%</b>
      </div>)}
    </details>}
  </div>
}

type Step={label?:string,value:string}
function Flow({steps}:{steps:Step[]}){
  return <ol className="chat-flow">{steps.map(({label,value},i)=><li key={i}>
    {i>0&&<ArrowRight aria-hidden/>}<div><b>{i+1}{label&&' · '+label}</b>{value}</div>
  </li>)}</ol>
}

// Read just the visual sentence. Keep ordinary replies, quotations and incomplete lists as plain text.
function illustration(text:string){
  const marks='①②③④⑤'
  const start=text.indexOf('①')
  if(start>=0){
    const rest=text.slice(start)
    const end=rest.search(/[.!。](?=\s|$)/)
    if(end<0)return
    const list=rest.slice(0,end)
    const numbers=list.match(/[①-⑳]/g)?.join('')
    if(!numbers||numbers.length<2||!marks.startsWith(numbers))return
    const rows:string[][]=[]
    for(const item of list.split(/[①-⑤]/).slice(1)){
      // Earlier replies also used Korean topic particles between the heading and its explanation.
      const pair=item.trim().match(/^(.{1,32}?)\s+—\s+(.+)$/)??item.trim().match(/^(.{1,20}?)[은는]\s+(.+)$/)
      if(!pair)return
      rows.push([pair[1],pair[2]])
    }
    const visual=<div className="chat-visual explanation">
      <table aria-label="항목별 설명"><thead><tr><th>항목</th><th>설명</th></tr></thead>
        <tbody>{rows.map(([label,value],i)=><tr key={i}>
          <th scope="row">{label}</th><td>{value}</td>
        </tr>)}</tbody>
      </table>
    </div>
    return {before:text.slice(0,start).trim(),visual,after:rest.slice(end+1).trim()}
  }
  const flow=text.match(/(?:^|[.!。]\s+)([^.!?。？\n→]{1,40} → [^.!?。？\n→]{1,40} → [^.!?。？\n→]{1,40})[.。](?=\s|$)/)
  if(!flow)return
  const steps=flow[1].split(' → ').map(value=>({value:value.trim()}))
  if(steps.some(s=>!s.value))return
  const offset=(flow.index??0)+flow[0].indexOf(flow[1])
  return {before:text.slice(0,offset).trim(),visual:<Flow steps={steps}/>,after:text.slice(offset+flow[1].length+1).trim()}
}

export function Turn({text,coverage}:{text:string,coverage?:Project['coverage']}){
  const lines=text.split('\n')
  const term=(label:string)=>lines.find(x=>x.startsWith(label+' — '))?.slice(label.length+3)
  const plan=term('제안')
  if(plan&&lines.length>=5&&term('처음 요청')){
    const steps=['결정 시점',term('예측 대상')?'예측 대상':'판단 단위','업무에서 할 일']
      .flatMap(label=>{const value=term(label);return value?[{label,value}]:[]})
    const questions=lines.filter(x=>x.endsWith('?')||x.endsWith('？')||x.startsWith('확인 질문'))
    return <><h3>이렇게 진행해 볼까요?</h3><div className="prose">{plan}</div>
      {steps.length>=2&&<Flow steps={steps}/>}
      <details className="terms"><summary>계획과 평가 조건 전체 보기</summary><div className="prose">{text}</div></details>
      {questions.map((q,i)=><p key={i}>{q}</p>)}</>
  }
  const block=illustration(text)
  const chart=coverage&&/빈칸|빈 값|비어 있|비어있|누락|결측/.test(text)&&<CoverageChart data={coverage}/>
  if(!block&&!chart)return <div className="prose">{text}</div>
  const tail=block?.after??text
  const question=tail.match(/(?:^|[.。!]\s+)([^.。!\n]+[?？](?:\n.*)?)$/)?.[1]
  const body=question?tail.slice(0,-question.length).trim():tail
  return <>{block?.before&&<div className="prose">{block.before}</div>}
    {block?.visual}
    {body&&<div className="prose">{body}</div>}
    {chart}
    {question&&<div className="prose chat-question">{question}</div>}
  </>
}
