"""Only invented, local in-memory emulation of the connector's native result shape."""
from copy import deepcopy
from pathlib import Path
import threading
import time
import pytest

from harness.recovery_epoch_guard import HistoricalExclusion, RecoveryEpochBinding, RecoveryEpochManifest
from harness.recovery_epoch_journal import RecoveryCheckpointJournal, _hash
from harness.recovery_checkpoint_mailbox import RecoveryCheckpointMailbox
from harness.recovery_library_operator import ReviewedTransition, PrivateLibraryPin, checked_current_read, prepare_library_checkpoint, service_library_checkpoint
from harness.source_intake_reservation import ApprovedSource

M=RecoveryEpochManifest('2'*32,('1'*32,),1,(HistoricalExclusion('past','completed_report',(),(),'invented'),))
B=RecoveryEpochBinding(M.epoch_id,M.sha256,'3'*32,'4'*32,'5'*32,'6'*32,'e'*64,'d'*64)
J=RecoveryCheckpointJournal(M.epoch_id,M.sha256,B.sha256)
A=ApprovedSource('synthetic:invented','synthetic:test',(),'https://fixture.invalid/test','a'*64,'b'*64)
P=PrivateLibraryPin('lib-invented','test-stable.json','personal-root:v1',0,J.sha256)

CREATE={'structuredContent':dict(operation='create_library_file',status='succeeded',library_file_id=P.library_file_id,
           file_name=P.basename,directory_id=P.directory_id,current_version_number=0,external_connectors_accessed=False)}
META=dict(kind='file',surface='library',model_generated=True,mime_type='application/json',name=P.basename,
          path='/'+P.basename,library_file_id=P.library_file_id,file_id='file-0',version_id='0',size_bytes=len(J.bytes))


class Library:
    def __init__(self):
        self.v=0; self.raw=J.bytes; self.writes=0; self.mutex=threading.Lock()
    def read(self,args):
        assert args==P.read_args()
        return {'structuredContent':{'results':[dict(version_id=str(self.v),name=P.basename,size_bytes=len(self.raw),
                    library_file_id=P.library_file_id,file_id='file-'+str(self.v),start_line=1,end_line=1,total_lines=1,
                    has_more=False,warnings=[],content=[self.raw.decode('utf-8')])]}}
    def replace(self,args):
        path=Path(args['file'])
        assert args==dict(file=str(path),library_file_id=P.library_file_id,expected_current_version=0)
        assert path.is_absolute() and path.name==P.basename
        with self.mutex:
            self.writes+=1
            if self.v!=args['expected_current_version']:
                return {'isError':True,'structuredContent':{'error_code':'CONFLICT'}}
            self.v+=1; self.raw=path.read_bytes()
        return {'isError':False,'structuredContent':dict(operation='replace_library_file',status='succeeded',
               library_file_id=P.library_file_id,file_id='file-'+str(self.v),file_name=P.basename,
               directory_id=P.directory_id,external_connectors_accessed=False,file_size_bytes=len(self.raw),
               current_version_number=self.v,xattrs=[{'name':'user.library-file-version','value':str(self.v)}])}


def runner(tmp):
    d=tmp/'requests';s=tmp/'stage';s.mkdir(parents=True,mode=0o700)
    stopped=threading.Event();got=[]
    gate=RecoveryCheckpointMailbox(d,binding=B,expected_binding_sha256=B.sha256,manifest=M,
             expected_store_identity_sha256=B.sha256,initial_version=0,initial_journal_bytes=J.bytes,
             expected_initial_checkpoint_sha256=J.sha256,timeout_seconds=10,poll_seconds=.01,cancelled=stopped.is_set)
    def execute():
        try:got.append(gate.checkpoint(source=A,phase='source',evidence_sha256='1'*64))
        except (RuntimeError,TimeoutError):pass
    t=threading.Thread(target=execute);t.start()
    until=time.monotonic()+2
    while not list(d.glob('*.request.json')) and time.monotonic()<until:time.sleep(.005)
    path,=d.glob('*.request.json')
    return path,dict(staging_directory=s,pin=P,binding=B,expected_binding_sha256=B.sha256,manifest=M,
        creation_result=CREATE,native_metadata=META,current_private_scope=lambda p,f:p==P and f=='file-0',
        reviewed_transition=ReviewedTransition(A.binding_sha256,'source','1'*64),fixture_source=A),got,stopped,t


def test_native_connector_roundtrip(tmp_path):
    path,kw,got,stop,t=runner(tmp_path)
    lib=Library()
    try:
        response,pin=service_library_checkpoint(path,read=lib.read,replace=lib.replace,**kw)
        t.join(2)
        assert response.exists() and got[0].phase=='source' and pin.version==lib.v==lib.writes==1
        assert _hash(lib.raw)==pin.checkpoint_sha256==got[0].checkpoint_sha256
    finally:stop.set();t.join()


@pytest.mark.parametrize('key,bad', [('name','other.json'),('version_id','00'),('size_bytes',1),
               ('start_line',True),('total_lines',2),('has_more',True),('warnings',['truncated']),
               ('library_file_id','other'),('content',['{}']),('file_id','')])
def test_malformed_or_stale_current_rejected(key,bad):
    r=Library().read(P.read_args());r['structuredContent']['results'][0][key]=bad
    with pytest.raises(ValueError):checked_current_read(r,P)


@pytest.mark.parametrize('bad', ['conflict','timeout','committed_wrong_name','nonsequential','wrong_read_file','stale_content'])
def test_ambiguous_or_stale_never_respond_or_retry(tmp_path,bad):
    path,kw,got,stop,t=runner(tmp_path);lib=Library()
    try:
        op=prepare_library_checkpoint(path,prior_current_read=lib.read(P.read_args()),**kw)
        args=op.replace_args()
        with pytest.raises(ValueError):op.replace_args()
        receipt=lib.replace(args)
        if bad=='conflict':receipt={'isError':True,'structuredContent':{'error_code':'CONFLICT'}}
        elif bad=='timeout':receipt={}
        elif bad=='nonsequential':receipt['structuredContent']['current_version_number']=2
        elif bad=='committed_wrong_name':receipt['structuredContent']['file_name']='other.json'
        with pytest.raises(ValueError):
            after=lib.read(op.readback_args(receipt));r=after['structuredContent']['results'][0]
            if bad=='wrong_read_file':r['file_id']='other'
            elif bad=='stale_content':r['content']=[J.bytes.decode()];r['size_bytes']=len(J.bytes)
            op.finish(after)
        assert not got and not list(path.parent.glob('*.response.json')) and lib.writes==1
        with pytest.raises(ValueError):op.readback_args(receipt)
        with pytest.raises((ValueError,FileExistsError)):prepare_library_checkpoint(path,prior_current_read=Library().read(P.read_args()),**kw)
    finally:stop.set();t.join()


def test_two_valid_local_claims_only_one_native_cas_can_receive_ack(tmp_path):
    lib=Library(); a=runner(tmp_path/'a'); b=runner(tmp_path/'b')
    try:
        ops=[prepare_library_checkpoint(z[0],prior_current_read=lib.read(P.read_args()),**z[1]) for z in (a,b)]
        results=[lib.replace(op.replace_args()) for op in ops]
        assert lib.v==1
        ops[0].finish(lib.read(ops[0].readback_args(results[0])))
        with pytest.raises(ValueError):ops[1].readback_args(results[1])
        assert not list(b[0].parent.glob('*.response.json'))
    finally:
        for z in (a,b):z[3].set();z[4].join()


@pytest.mark.parametrize('fault',['scope','wrong_root','stale_meta','wrong_store','wrong_evidence','wrong_source'])
def test_refuse_unverified_scope_or_unreviewed_transition(tmp_path,fault):
    path,kw,got,stop,t=runner(tmp_path);lib=Library()
    try:
        if fault=='scope':kw['current_private_scope']=None
        elif fault=='wrong_root':kw['native_metadata']=META|{'path':'/shared/'+P.basename}
        elif fault=='stale_meta':kw['native_metadata']=META|{'file_id':'different'}
        elif fault=='wrong_store':kw['creation_result']={'structuredContent':CREATE['structuredContent']|{'library_file_id':'other'}}
        elif fault=='wrong_source':kw['reviewed_transition']=ReviewedTransition('b'*64,'source','1'*64)
        else:kw['reviewed_transition']=ReviewedTransition(A.binding_sha256,'source','2'*64)
        with pytest.raises(ValueError):
            service_library_checkpoint(path,read=lib.read,replace=lib.replace,**kw)
        assert not got and lib.writes==0 and not list(path.parent.glob('*.response.json'))
    finally:stop.set();t.join()
