import {useRef,useState} from 'react'
import {FolderOpen,LoaderCircle} from 'lucide-react'
import {Modal} from './controls'
import {nice} from './api'

export type TableFile={file:File|{name:string,size:number,index:number},folder:string}

export function picked(files:File[]){
  return files.map(file=>({file,folder:file.webkitRelativePath?.split('/').slice(0,-1).join('/')||''}))
}

export function tables(items:TableFile[]){
  return items.filter(({file,folder})=>/\.(csv|xlsx)$/i.test(file.name)
    &&!/^(\.|~\$)/.test(file.name)&&!folder.split('/').some(name=>name.startsWith('.')))
    .sort((a,b)=>(a.folder+'/'+a.file.name).localeCompare(b.folder+'/'+b.file.name,'ko',{numeric:true}))
}

// Collect the handles before the drop event ends. Chromium returns directories in batches.
export async function dropped(data:DataTransfer){
  const handles=Array.from(data.items).filter(x=>x.kind==='file').map(x=>x.webkitGetAsEntry?.())
  if(!handles.some(x=>x?.isDirectory))return picked(Array.from(data.files))
  const result:TableFile[]=[]
  async function visit(entry:FileSystemEntry){
    if(entry.name.startsWith('.'))return
    if(entry.isFile){
      if(!/\.(csv|xlsx)$/i.test(entry.name))return
      const file=await new Promise<File>((ok,fail)=>(entry as FileSystemFileEntry).file(ok,fail))
      result.push({file,folder:entry.fullPath.slice(1).split('/').slice(0,-1).join('/')})
    }else{
      const reader=(entry as FileSystemDirectoryEntry).createReader()
      while(true){
        const batch=await new Promise<FileSystemEntry[]>((ok,fail)=>reader.readEntries(ok,fail))
        if(!batch.length)break
        for(const child of batch)await visit(child)
      }
    }
  }
  for(const item of handles){
    if(!item)throw Error('읽을 수 없는 항목이 있어요. 폴더 첨부로 다시 선택하세요.')
    await visit(item)
  }
  return result
}

export function FolderPicker({select}:{select:(files:File[])=>void}){
  const ref=useRef<HTMLInputElement>(null)
  return <><button className="soft" onClick={()=>ref.current?.click()}><FolderOpen/>폴더 첨부</button>
    <input type="file" hidden multiple ref={ref} aria-label="폴더 선택" {...{webkitdirectory:''}}
      onChange={e=>{select(Array.from(e.target.files||[]));e.target.value=''}}/></>
}

const training=(item:TableFile)=>/^train(?:[_. -]|$)/i.test(item.file.name)
const merged=(item:TableFile)=>/(^|[_. -])(merged|병합)\.(csv|xlsx)$/i.test(item.file.name)
const size=(bytes:number)=>bytes<1000?bytes+' B':bytes<1e6?nice(bytes/1000)+' KB':bytes<1e9?nice(bytes/1e6)+' MB':nice(bytes/1e9)+' GB'
function trainingFirst(items:TableFile[]){
  return [...items].sort((a,b)=>Number(training(b))-Number(training(a)))
}
function suggested(items:TableFile[]){
  const ready=items.filter(merged)
  if(ready.length>1||items.filter(training).length>1)return []
  if(ready.length)return ready
  return trainingFirst(items.filter(x=>!/^(test|sample[ _-]?submission|submission)([_. -]|$)/i.test(x.file.name)))
}

export function TableSelection({items,busy,error,apply,close,reset}:{items:TableFile[],busy:boolean,error:string,
  apply:(files:TableFile[],large:boolean)=>void,close:()=>void,reset:()=>void}){
  const native='index' in items[0].file
  const [large,preferLarge]=useState(false)
  const folders=[...new Set(items.map(item=>item.folder))]
  const [folder,filter]=useState('')
  const shown=items.filter(item=>!folder||item.folder===folder)
  const several=shown.filter(training).length>1||shown.filter(merged).length>1
  const [selected,setSelected]=useState(()=>suggested(items))
  function select(next:TableFile[]){reset();setSelected(next)}
  const total=selected.reduce((sum,x)=>sum+x.file.size,0)
  const localCsv=native&&selected.length>0&&selected.every(x=>/\.csv$/i.test(x.file.name))
  const automatic=total>70_000_000
  const limit=automatic&&!localCsv?(native?'엑셀이 포함된 자료는 70MB까지예요. 큰 파일은 UTF-8 CSV로 저장해 주세요.':
    '선택한 파일의 합계가 70MB를 넘어요. 데스크톱 앱에서 파일 또는 폴더 첨부 버튼으로 CSV를 선택하세요.'):
    !native&&selected.length>1000?'한 번에 1,000개까지 선택할 수 있어요.':''
  function first(item:TableFile){select([item,...selected.filter(x=>x!==item)])}
  return <Modal title="분석할 파일 선택" close={()=>{if(!busy)close()}}>
    {items.length>1&&<p>{several?'여러 자료가 들어 있어요. 아래에서 분석할 폴더나 파일을 선택하세요.':'같은 열을 가진 표는 행을 이어 붙여요. 다른 표는 공통 열 하나로 연결해요. 보조 표에는 항목마다 한 행씩 있어야 해요.'}</p>}
    {folders.length>1&&<label>폴더<select disabled={busy} value={folder} onChange={e=>{
      const next=e.target.value
      filter(next);select(suggested(items.filter(item=>!next||item.folder===next)))
    }}><option value="">전체 폴더</option>{folders.filter(Boolean).map(f=><option key={f}>{f}</option>)}</select></label>}
    {folders.length===1&&folders[0]&&<div className="foldername"><FolderOpen/>{folders[0]}</div>}
    <div className="filetotal"><strong>{selected.length} / {shown.length}개 선택 · {size(total)}</strong>
      {!several&&shown.some(merged)&&shown.some(training)&&<button disabled={busy} onClick={()=>select(suggested(shown.filter(x=>!merged(x))))}>원본 선택</button>}
      <button disabled={busy} onClick={()=>select(selected.length===shown.length?[]:trainingFirst(shown))}>
        {selected.length===shown.length?'전체 해제':'전체 선택'}</button></div>
    <div className="tablefiles">
      {shown.map((item,i)=>{
        const checked=selected.includes(item)
        return <div key={i} className="tablerow">
          <label className="check"><input type="checkbox" checked={checked} disabled={busy} onChange={()=>
            select(checked?selected.filter(x=>x!==item):[...selected,item])}/>
            <span>{item.file.name}{!folder&&folders.length>1&&<small>{item.folder}</small>}</span></label>
          {checked&&selected.length>1&&(selected[0]===item?<b>기준</b>:
            <button disabled={busy} onClick={()=>first(item)} aria-label={item.file.name+' 기준으로 설정'}>기준으로</button>)}
          <small>{size(item.file.size)}</small>
        </div>
      })}
    </div>
    {shown.some(merged)&&<small>병합본과 원본 중 한쪽만 선택하세요.</small>}
    {localCsv?<><label className="check"><input type="checkbox" checked={large||automatic} disabled={busy||automatic}
      onChange={e=>{preferLarge(e.target.checked);reset()}}/>대용량 모드로 학습하기</label>
      <small>이 PC에서 XGBoost로 수치나 0·1을 예측해요. 70MB 또는 50만 행을 넘는 CSV는 자동으로 전환돼요. UTF-8 CSV로 준비하세요.</small></>:
      <small>{native?'엑셀을 포함하면 70MB, 50만 행까지예요. 더 큰 자료는 UTF-8 CSV로 준비하세요.':'선택한 파일 합계와 합친 표는 각각 70MB까지예요.'}</small>}
    {(limit||error)&&<p role="alert">{limit||error}</p>}
    <div className="buttons">
      <button className="plain" disabled={busy} onClick={close}>취소</button>
      <button className="primary" disabled={busy||!selected.length||!!limit} onClick={()=>apply(selected,localCsv&&(large||automatic))}>
        {busy?<><LoaderCircle className="spin"/>파일 읽는 중</>:selected.length+'개 첨부'}</button>
    </div>
  </Modal>
}
