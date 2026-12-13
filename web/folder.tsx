import {useEffect,useRef,useState} from 'react'
import {ChevronDown,FolderOpen,LoaderCircle} from 'lucide-react'
import {Modal} from './controls'
import {api,nice,type Selection} from './api'

export type TableFile={file:File|{name:string,size:number,index:number},folder:string}
export type NativeSelection={ticket:string,indices:number[],large:boolean}

// Only the desktop host can put paths on the private pipe. The UI handles ids and display names.
export function useNativePicker(enabled:boolean,fail:(error:string)=>void,submit:(choice:NativeSelection)=>Promise<void>,prediction=false){
  const [ticket,authorize]=useState('')
  const [items,review]=useState<TableFile[]>([])
  const [busy,wait]=useState(false)
  const [drag,hover]=useState(false)
  const [error,setError]=useState('')
  function close(){review([]);authorize('');setError('');hover(false)}
  async function pick(mode:'files'|'folder'|'drop',drop_id?:string){
    if(!enabled||busy)return
    wait(true);fail('');setError('')
    try{
      const result=await api<Selection>('desktop/pick',{mode,ticket,drop_id})
      if(result.ticket){
        const existing=new Map<number,TableFile>()
        for(const item of items)if('index' in item.file)existing.set(item.file.index,item)
        const next=tables(result.entries.map(({folder,name,size},index)=>existing.get(index)??{file:{name,size,index},folder}))
        if(!next.length)throw Error('폴더나 ZIP에 읽을 수 있는 표 파일이 없어요.')
        authorize(result.ticket);review(next)
      }
    }catch(e){
      if(items.length)setError((e as Error).message)
      else fail((e as Error).message)
    }finally{wait(false)}
  }
  useEffect(()=>{
    if(!enabled||busy)return
    function over(e:Event){hover((e as CustomEvent<boolean>).detail)}
    function drop(e:Event){hover(false);pick('drop',(e as CustomEvent<string>).detail)}
    window.addEventListener('studio-drag',over)
    window.addEventListener('studio-drop',drop)
    return ()=>{window.removeEventListener('studio-drag',over);window.removeEventListener('studio-drop',drop)}
  })
  async function apply(files:TableFile[],large:boolean){
    if(busy)return
    wait(true);setError('')
    try{
      const indices=files.map(({file})=>{
        if(!('index' in file))throw Error('파일을 다시 선택하세요.')
        return file.index
      })
      await submit({ticket,indices,large});close()
    }catch(e){setError((e as Error).message)}finally{wait(false)}
  }
  const dialog=!!items.length&&<TableSelection items={items} busy={busy} error={error} apply={apply}
    reset={()=>setError('')} close={close} addFolder={()=>pick('folder')} prediction={prediction}/>
  return {pick,dialog,drag,busy}
}

export function picked(files:File[]){
  return files.map(file=>({file,folder:file.webkitRelativePath?.split('/').slice(0,-1).join('/')||''}))
}

export function tables(items:TableFile[]){
  return items.filter(({file,folder})=>('index' in file||/\.(csv|xlsx)$/i.test(file.name))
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

export function FolderPicker({select,add=false,disabled=false}:{select:(files:File[])=>void,add?:boolean,disabled?:boolean}){
  const ref=useRef<HTMLInputElement>(null)
  return <><button className="soft" disabled={disabled} onClick={()=>ref.current?.click()}><FolderOpen/>{add?'폴더 추가':'폴더 첨부'}</button>
    <input type="file" hidden multiple ref={ref} aria-label="폴더 선택" {...{webkitdirectory:''}}
      onChange={e=>{select(Array.from(e.target.files||[]));e.target.value=''}}/></>
}

const training=(item:TableFile)=>/^train(?:[_. -]|$)/i.test(item.file.name)
const merged=(item:TableFile)=>/(^|[_. -])(merged|병합)\.[^.]+(\.gz)?$/i.test(item.file.name)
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

export function TableSelection({items,busy,error,apply,close,reset,addFolder,prediction=false}:{items:TableFile[],busy:boolean,error:string,prediction?:boolean,
  apply:(files:TableFile[],large:boolean)=>void,close:()=>void,reset:()=>void,addFolder:(files:File[])=>void}){
  const native='index' in items[0].file
  const [large,preferLarge]=useState(false)
  const groups=new Map<string,TableFile[]>()
  for(const item of items){
    if(!groups.has(item.folder))groups.set(item.folder,[])
    groups.get(item.folder)!.push(item)
  }
  const multiple=groups.size>1
  const [selected,setSelected]=useState<TableFile[]>(()=>multiple?[]:prediction&&items.length===1?items:suggested(items))
  const [folded,fold]=useState(()=>new Set(groups.size>2?groups.keys():[]))
  const chosen=new Set(selected)
  const total=selected.reduce((sum,x)=>sum+x.file.size,0)
  const automatic=total>70_000_000
  const limit=native?'':automatic?'합계가 70MB를 넘어요. 데스크톱 앱에서 파일 첨부나 폴더 첨부 버튼을 이용하세요.':
    selected.length>1000?'한 번에 1,000개까지 선택할 수 있어요.':''
  function select(next:TableFile[]){reset();setSelected(next)}
  function expand(folder:string,open:boolean){
    const next=new Set(folded)
    if(open)next.delete(folder)
    else next.add(folder)
    fold(next)
  }
  function replaceFolder(folder:string,files:TableFile[]){
    const remaining=selected.filter(x=>x.folder!==folder)
    select(selected[0]?.folder===folder?[...files,...remaining]:[...remaining,...files])
    if(files.length)expand(folder,true)
  }
  const all=multiple?[...groups.values()].flatMap(suggested):trainingFirst(items)
  const clear=selected.length>0&&all.every(x=>chosen.has(x))
  return <Modal title={prediction?'예측할 파일 선택':'분석할 파일 선택'} close={()=>{if(!busy)close()}}>
    <div className="folderintro">
      <p>{multiple?'한 프로젝트에 함께 쓸 폴더를 체크하세요. 폴더를 펼치면 파일을 따로 고를 수 있어요.':
        '같은 열을 가진 표는 행을 이어 붙여요. 다른 표는 공통 열 하나로 연결해요.'}</p>
      {native?<button className="soft" disabled={busy} onClick={()=>addFolder([])}><FolderOpen/>폴더 추가</button>:
        <FolderPicker select={addFolder} add disabled={busy}/>}
    </div>
    {!multiple&&items[0].folder&&<div className="foldername"><FolderOpen/>{items[0].folder}</div>}
    <div className="filetotal"><strong aria-live="polite">{selected.length} / {items.length}개 선택 · {size(total)}</strong>
      {(clear||all.length>0)&&<button disabled={busy} onClick={()=>select(clear?[]:all)}>
        {clear?'전체 해제':multiple?'추천 파일 선택':'전체 선택'}</button>}
    </div>
    <div className={'tablefiles'+(multiple?' grouped':'')}>
      {[...groups].map(([folder,files])=>{
        const count=files.filter(x=>chosen.has(x)).length
        const open=!folded.has(folder)
        const name=folder||'개별 파일'
        const recommended=suggested(files)
        const originals=files.some(merged)&&files.some(training)?suggested(files.filter(x=>!merged(x))):[]
        return <div className="tablegroup" key={folder}>
          {multiple&&<div className="folderrow">
            <label className="check"><input type="checkbox" checked={count>0} disabled={busy} aria-label={name+' 폴더 선택'}
              onChange={()=>replaceFolder(folder,count?[]:recommended.length?recommended:trainingFirst(files))}/><FolderOpen/><span>{name}</span></label>
            <button aria-label={name+' 파일 목록'} aria-expanded={open} onClick={()=>expand(folder,!open)}>
              {count} / {files.length}개<ChevronDown/></button>
          </div>}
          {open&&<>
            {!!originals.length&&<div className="sourcechoice">병합본과 원본 중 한쪽만 선택하세요.
              <button disabled={busy} onClick={()=>replaceFolder(folder,originals)}>원본 선택</button></div>}
            {files.map((item,i)=>{
              const checked=chosen.has(item)
              return <div key={i} className="tablerow">
                <label className="check"><input type="checkbox" checked={checked} disabled={busy} onChange={()=>
                  select(checked?selected.filter(x=>x!==item):[...selected,item])}/>
                  <span>{item.file.name}</span></label>
                {checked&&selected.length>1&&(selected[0]===item?<b>기준</b>:
                  <button disabled={busy} onClick={()=>select([item,...selected.filter(x=>x!==item)])}
                    aria-label={item.file.name+' 기준으로 설정'}>기준으로</button>)}
                <small>{size(item.file.size)}</small>
              </div>
            })}
          </>}
        </div>
      })}
    </div>
    {prediction?<small>입력 양식에 맞는 열만 선택하세요. 큰 자료는 나눠 읽고 결과는 CSV 하나로 저장해요.</small>:
    native?<><label className="check"><input type="checkbox" checked={large||automatic} disabled={busy||automatic}
      onChange={e=>{preferLarge(e.target.checked);reset()}}/>대용량 모드로 학습하기{automatic&&' · 자동 적용'}</label>
      <small>70MB 또는 50만 행을 넘으면 자동으로 전환해요. 이 PC에서 XGBoost로 수치나 0·1을 예측해요.</small></>:
      <small>선택한 파일 합계와 합친 표는 각각 70MB까지예요.</small>}
    {(limit||error)&&<p role="alert">{limit||error}</p>}
    <div className="buttons">
      <button className="plain" disabled={busy} onClick={close}>취소</button>
      <button className="primary" disabled={busy||!selected.length||!!limit} onClick={()=>apply(selected,native&&(large||automatic))}>
        {busy?<><LoaderCircle className="spin"/>{prediction?'예측 준비 및 실행 중':'파일 읽는 중'}</>:selected.length+(prediction?'개 파일로 예측':'개 첨부')}</button>
    </div>
  </Modal>
}
