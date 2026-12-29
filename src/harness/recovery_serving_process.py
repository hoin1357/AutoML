"""Owned POSIX Studio serving-process restart proof (no automatic launch).

A trusted host must explicitly start the original native app through this
supervisor. This is not a retrospective PID-adoption tool. Only owned process
handles, a private inherited challenge channel and an actual loopback listener
can establish the old/new server identity. No connector, publisher or evaluator
body is opened here. Existing approved runtime/registry and independent journal
readback are still required. Loss of this live supervisor loses restart proof.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,field,replace
import base64
import json
import multiprocessing as mp
from multiprocessing import spawn
import os
from pathlib import Path
import re
import secrets
import select
import socket
import stat
import sys
from threading import Lock, Thread
from time import monotonic,sleep

import psutil

from .recovery_epoch_guard import _id,_digest,_need
from .recovery_epoch_journal import RecoveryCheckpointJournal,_canonical,_hash,_unique
from .recovery_runtime_gate import NativeLoopRecoveryConfig,runtime_build_pins

_SCHEMA='recovery-owned-serving-ipc.v1'
_LIMIT=48*1024*1024  # bounded opaque native-result frame (32 MiB + base64)
_NATIVE_FRAME_LIMIT=32*1024*1024
_REQUEST_FRAME_LIMIT=16*1024
_TIMEOUT=30.0


def _message(**fields):return _canonical(dict(schema_version=_SCHEMA,**fields))


def _receive(connection,timeout=_TIMEOUT):
    _need(connection.poll(timeout),'Serving process did not answer; no restart proof.')
    raw=connection.recv_bytes(_LIMIT)
    value=json.loads(raw.decode('utf-8'),object_pairs_hook=_unique)
    _need(type(value) is dict and value.get('schema_version')==_SCHEMA and _canonical(value)==raw,
          'Invalid private serving-process response.')
    return value


def _send(connection,**fields):
    raw=_message(**fields);_need(len(raw)<=_LIMIT)
    connection.send_bytes(raw)


def _frame(raw,limit):
    _need(type(raw) is bytes and 0<len(raw)<=limit)
    return base64.b64encode(raw).decode('ascii')


def _unframe(value,limit):
    _need(type(value) is str and 0<len(value)<=4*((limit+2)//3))
    raw=base64.b64decode(value,validate=True)
    _need(_frame(raw,limit)==value)
    return raw


def _secure_path(path,*,directory):
    p=Path(path)
    _need(p.is_absolute() and p.resolve(strict=True)==p)
    s=p.lstat()
    _need((stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode))
          and s.st_uid==os.geteuid() and not s.st_mode&0o077)
    return p,s


def _store_pin(config):
    _need(type(config) is dict and set(config)=={'registry_path','registry_id','ledgers'}
          and type(config['ledgers']) is list and len(config['ledgers'])==3)
    items=[{'path':config['registry_path'],'store_id':config['registry_id']},*config['ledgers']]
    result=[]
    for item in items:
        _need(type(item) is dict and set(item)=={'path','store_id'})
        p,s=_secure_path(item['path'],directory=False)
        result.append((str(p),_id(item['store_id']),s.st_dev,s.st_ino))
    _need(len({x[1] for x in result})==4 and len({x[2:] for x in result})==4)
    return tuple(result)


@dataclass(frozen=True,repr=False)
class ServingLaunchConfig:
    """Trusted original host configuration; may not initialize stores/epoch.

    Caller supplies the explicitly reviewed original card(s) and existing
    private storage paths from the approved host, never HTTP or a mailbox.
    `enable_live_sources` is a separate trusted launch setting; no default
    live source authorization. This module never starts itself automatically.
    """
    registry_config:dict
    recovery:NativeLoopRecoveryConfig
    private_root:Path
    storage:Path
    sources:tuple
    enable_live_sources:bool=False

    def __post_init__(self):
        from .native_loop_admission_runtime import _frozen_card
        _need(type(self.recovery) is NativeLoopRecoveryConfig and type(self.sources) is tuple
              and type(self.enable_live_sources) is bool)
        cfg=json.loads(_canonical(self.registry_config).decode('utf-8'))
        _store_pin(cfg)
        object.__setattr__(self,'registry_config',cfg)
        for field in ('private_root','storage'):
            p,_=_secure_path(getattr(self,field),directory=True);object.__setattr__(self,field,p)
        _need(not self.private_root.is_relative_to(self.storage) and not self.storage.is_relative_to(self.private_root))
        object.__setattr__(self,'sources',tuple(_frozen_card(s) for s in self.sources))
        self.validate()

    def validate(self):
        from .model_lab.app_evaluator_process import _open_registry
        pin=_store_pin(self.registry_config)
        r=self.recovery
        _need(tuple(x[1] for x in pin)==(r.binding.registry_id,r.binding.intake_id,r.binding.confirmation_id,r.binding.final_id))
        registry,*_= _open_registry(self.registry_config,recovery_binding_sha256=r.expected_binding_sha256)
        r.verify_local(registry)
        _need(runtime_build_pins()==(r.binding.engine_sha256,r.binding.dependency_sha256))
        for source in self.sources:
            r.check_card(source)
            _need(source.base.fixture_only or self.enable_live_sources)
        return pin

    def publication_only(self,*,journal,version):
        _need(type(journal) is RecoveryCheckpointJournal and type(version) is int
              and journal.events and journal.events[-1].phase=='final_committed'
              and journal.epoch_id==self.recovery.binding.epoch_id
              and journal.store_identity_sha256==self.recovery.expected_store_identity_sha256
              and journal.history_manifest_sha256==self.recovery.expected_manifest_sha256)
        return replace(self,recovery=replace(self.recovery,initial_version=version,initial_journal_bytes=journal.bytes,
                            expected_initial_checkpoint_sha256=journal.sha256,reviewed_cards=()),sources=(),enable_live_sources=False)


@dataclass(frozen=True,repr=False)
class _CheckpointBootstrap:
    """Trusted independently pinned parent configuration, not an IPC action.

    No reusable ACL boolean; each transaction requires new exact evidence of
    current owner-private scope from the trusted connector host.
    """
    pin:object
    creation_result:dict
    staging_directory:Path
    expected_authorization_sha256:str
    staging_identity:tuple[int,int]=field(init=False)

    def __post_init__(self):
        from .recovery_library_operator import PrivateLibraryPin
        from .recovery_host_relay import _native_json_value
        _need(type(self.pin) is PrivateLibraryPin and type(self.creation_result) is dict)
        _native_json_value(self.creation_result)
        _digest(self.expected_authorization_sha256)
        p,s=_secure_path(self.staging_directory,directory=True)
        object.__setattr__(self,'staging_directory',p)
        object.__setattr__(self,'staging_identity',(s.st_dev,s.st_ino))
        raw=_canonical(self.creation_result);_need(0<len(raw)<=16*1024*1024)
        object.__setattr__(self,'creation_result',json.loads(raw.decode('utf-8'),object_pairs_hook=_unique))

    @property
    def sha256(self):
        p,s=_secure_path(self.staging_directory,directory=True)
        _need((s.st_dev,s.st_ino)==self.staging_identity,'Approved staging directory identity differs.')
        return _hash(_canonical(dict(pin=asdict(self.pin),creation_sha256=_hash(_canonical(self.creation_result)),
                                  staging_directory=str(p),staging_identity=self.staging_identity,
                                  expected_authorization_sha256=self.expected_authorization_sha256)))


@dataclass(frozen=True,slots=True,repr=False)
class ServingProcessIdentity:
    pid:int
    born_ns:int
    start_ticks:int
    kernel_boot_sha256:str
    executable_sha256:str
    argv_sha256:str
    command_mode:str

    @property
    def boot_id(self):return _hash(_canonical(asdict(self)))[:32]


def _start_ticks(pid):
    # Linux /proc starttime (field 22), not a caller/self-reported UUID.
    # Only our own spawned process is inspected. Read the parenthesized
    # command safely, which may itself contain spaces.
    raw=Path('/proc')/str(pid)/'stat'
    tail=raw.read_text(encoding='ascii').rsplit(')',1)[1].split()
    return int(tail[19])


def _identity(process,mode):
    _need(mode in ('original','publication_only') and type(process.pid) is int and process.pid>0 and process.is_alive())
    p=psutil.Process(process.pid)
    _need(p.ppid()==os.getpid())
    exe=Path(p.exe()).resolve(strict=True)
    _need(exe==Path(sys.executable).resolve(strict=True),'Owned server executable differs.')
    executable=exe.stat()
    _need(stat.S_ISREG(executable.st_mode))
    executable_pin=_hash(_canonical(dict(path=str(exe),device=executable.st_dev,inode=executable.st_ino,
                                        bytes_sha256=_hash(exe.read_bytes()))))
    argv=p.cmdline()
    # The fixed multiprocessing spawn child has no arbitrary CLI callback,
    # path, source or token in argv. Confirm the interpreter's exact expected
    # generated command (apart from the OS-generated pipe handle numbers).
    program=[v for v in argv if v.startswith('from multiprocessing.spawn import spawn_main; spawn_main(')]
    _need(len(program)==1)
    match=re.fullmatch(r'from multiprocessing\.spawn import spawn_main; spawn_main\(tracker_fd=(\d+), pipe_handle=(\d+)\)',program[0])
    _need(match is not None)
    command=[os.fsdecode(x) for x in spawn.get_command_line(tracker_fd=int(match[1]),pipe_handle=int(match[2]))]
    _need(argv==command,'Owned server command differs.')
    born=p.create_time()
    return ServingProcessIdentity(process.pid,int(born*1_000_000_000),_start_ticks(process.pid),
               _hash(Path('/proc/sys/kernel/random/boot_id').read_bytes()),executable_pin,
               _hash(_canonical(argv)),mode)


def _listener(pid,port):
    _need(any(c.status==psutil.CONN_LISTEN and c.laddr and c.laddr.ip=='127.0.0.1' and c.laddr.port==port
              for c in psutil.Process(pid).net_connections(kind='tcp')),
          'Owned serving process does not own its pinned loopback listener.')


def _status_args(project_id,source_binding_sha256,current_version,current_journal):
    _id(project_id);_digest(source_binding_sha256)
    _need(type(current_version) is int and current_version>=0 and type(current_journal) is RecoveryCheckpointJournal
          and RecoveryCheckpointJournal.read(current_journal.bytes)==current_journal)
    return dict(project_id=project_id,source_binding_sha256=source_binding_sha256,current_version=current_version,
                journal_b64=base64.b64encode(current_journal.bytes).decode('ascii'))


def _decode_status(value):
    _need(type(value) is dict and set(value)=={'project_id','source_binding_sha256','current_version','journal_b64'})
    j=RecoveryCheckpointJournal.read(base64.b64decode(value['journal_b64'],validate=True))
    _need(value==_status_args(value['project_id'],value['source_binding_sha256'],value['current_version'],j))
    return dict(project_id=value['project_id'],source_binding_sha256=value['source_binding_sha256'],
                current_version=value['current_version'],current_journal=j)


def _child_inventory(host,value):
    """Read exact native persisted inventory/selected v3 input proof, metadata only."""
    from .recovery_host_runtime import current_serving_snapshot
    from .recovery_publication_backup import _prediction_inventory
    _need(type(value) is dict and set(value)=={'status','prediction_id','input_sha256','input_kind'})
    status=_decode_status(value['status']);snapshot=current_serving_snapshot(host,**status)
    publication=host.publication;pid=status['project_id']
    saved=publication.read(pid);ids=sorted(_prediction_inventory(publication,pid,saved))
    selected=value['prediction_id'];record=None
    if selected is None:
        _need(value['input_sha256'] is None and value['input_kind'] is None)
    else:
        _need(_id(selected) in ids and value['input_kind'] in ('flat_feature_csv','bundle_fact_csv'))
        digest=publication.verify_prediction_input(pid,selected,expected_input_sha256=_digest(value['input_sha256']),
                                                    expected_kind=value['input_kind'])
        snap=publication._snapshot(pid,saved);doc=snap._record(snap._pred_dir(pid)/(selected+'.json'),saved)
        _need(doc['digest']==digest and doc['submitted_input_sha256']==value['input_sha256']
              and doc['submitted_input_kind']==value['input_kind'])
        record=dict(id=selected,digest=digest,input_sha256=doc['submitted_input_sha256'],
                    input_kind=doc['submitted_input_kind'],rows=len(doc['predictions']))
    return dict(snapshot=asdict(snapshot),ids=ids,record=record)


def _checkpoint_child_command(port,kind,value):
    """Exact private checkpoint operations only. Any uncertainty burns port."""
    from .recovery_host_runtime import PendingCheckpoint
    from .recovery_connector_adapter import PrivateCheckpointScopeEvidence
    from .recovery_library_operator import PrivateLibraryPin
    try:
        _need(port is not None)
        if kind=='checkpoint_abort':
            _need(value is None);port.abort();return {'kind':'blocked'}
        if kind=='checkpoint_pending':
            _need(value is None)
            pending=port.pending()
            _need(pending is None or type(pending) is PendingCheckpoint)
            return {'kind':'pending','pending':None if pending is None else asdict(pending)}
        if kind=='checkpoint_begin':
            _need(type(value) is dict and set(value)=={'pending','prior_current_read','native_metadata','scope_evidence'}
                  and type(value['prior_current_read']) is dict and type(value['native_metadata']) is dict)
            frame=port.begin(PendingCheckpoint.read(value['pending']),prior_current_read=value['prior_current_read'],
                             native_metadata=value['native_metadata'],scope_evidence=PrivateCheckpointScopeEvidence.read(value['scope_evidence']))
            return {'kind':'call','frame_b64':_frame(frame,_REQUEST_FRAME_LIMIT)}
        _need(kind=='checkpoint_result' and type(value) is dict and set(value)=={'frame_b64'})
        answer=port.accept_result(_unframe(value['frame_b64'],_NATIVE_FRAME_LIMIT))
        if type(answer) is bytes:return {'kind':'call','frame_b64':_frame(answer,_REQUEST_FRAME_LIMIT)}
        _need(type(answer) is PrivateLibraryPin)
        return {'kind':'done','pin':asdict(answer)}
    except Exception:
        if port is not None:port.abort()
        return {'kind':'blocked'}


def _serving_child(pipe,listener,launch,mode,project_id,token,checkpoint_bootstrap=None):
    """Fixed trusted spawn target. Only metadata enters the live IPC protocol."""
    import uvicorn
    from .recovery_host_runtime import build_recovery_studio_host,current_serving_snapshot
    host=build_recovery_studio_host(registry_config=launch.registry_config,recovery=launch.recovery,
            private_root=launch.private_root,storage=launch.storage,sources=launch.sources,mode=mode,
            origin=f'http://127.0.0.1:{listener.getsockname()[1]}',token=token,project_id=project_id,
            enable_live_sources=launch.enable_live_sources)
    port=None
    if checkpoint_bootstrap is not None:
        from .recovery_host_runtime import RecoveryHostCheckpointPort
        _need(type(checkpoint_bootstrap) is _CheckpointBootstrap and mode=='original')
        port=RecoveryHostCheckpointPort(host,pin=checkpoint_bootstrap.pin,creation_result=checkpoint_bootstrap.creation_result,
              staging_directory=checkpoint_bootstrap.staging_directory,
              expected_authorization_sha256=checkpoint_bootstrap.expected_authorization_sha256)
    pin=launch.validate()
    server=uvicorn.Server(uvicorn.Config(host.app,log_level='warning',access_log=False,timeout_graceful_shutdown=10))
    thread=Thread(target=lambda:server.run(sockets=[listener]),daemon=True);thread.start()
    try:
        until=monotonic()+_TIMEOUT
        while not server.started and thread.is_alive() and monotonic()<until:sleep(.02)
        _need(server.started and thread.is_alive(),'Native app did not start.')
        readiness=dict(kind='ready',pid=os.getpid(),mode=mode,port=listener.getsockname()[1],
                       store_sha256=_hash(_canonical(pin)),build=list(runtime_build_pins()))
        if checkpoint_bootstrap is not None:readiness['checkpoint_bridge_sha256']=checkpoint_bootstrap.sha256
        _send(pipe,**readiness)
        seen=set()
        while True:
            if not pipe.poll(.2):
                if not thread.is_alive():return
                continue
            req=_receive(pipe,1)
            _need(set(req)=={'schema_version','kind','nonce','value'} and req['kind'] in ('probe','snapshot','inventory','stop','abort',
                  'checkpoint_pending','checkpoint_begin','checkpoint_result','checkpoint_abort')
                  and _id(req['nonce']) not in seen)
            seen.add(req['nonce'])
            # Bound the lifetime's status operations; no arbitrary command or
            # requests for metadata files, rows, model or prediction bodies.
            _need(len(seen)<=4096)
            kind=req['kind'];value=req['value']
            if kind in ('probe','abort'):
                _need(value is None)
                answer=dict(pid=os.getpid(),mode=mode,port=listener.getsockname()[1])
            elif kind=='inventory':
                answer=_child_inventory(host,value)
            elif kind in ('checkpoint_pending','checkpoint_begin','checkpoint_result','checkpoint_abort'):
                answer=_checkpoint_child_command(port,kind,value)
            else:
                snapshot=current_serving_snapshot(host,**_decode_status(value))
                answer=asdict(snapshot)
            _send(pipe,kind=kind,nonce=req['nonce'],value=answer)
            if kind in ('stop','abort'):break
    finally:
        if port is not None:port.abort()
        server.should_exit=True
        thread.join(_TIMEOUT)
        listener.close();pipe.close()
        _need(not thread.is_alive(),'Owned Studio server did not exit.')


class _OwnedChild:
    """Only this supervisor-created handle may establish or stop a server."""
    def __init__(self,*,target,launch,mode,project_id,checkpoint_bootstrap=None):
        _need(os.name=='posix' and hasattr(os,'pidfd_open') and Path('/proc/self/stat').is_file(),
              'Require POSIX/Linux owned process identity and exit handle.')
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe(duplex=True)
        listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        listener.bind(('127.0.0.1',0));listener.listen(32)
        self.port=listener.getsockname()[1];self.mode=mode;self.origin=f'http://127.0.0.1:{self.port}'
        self.token=secrets.token_urlsafe(32);self.pipe=parent;self.client=None;self.pidfd=None
        args=(child,listener,launch,mode,project_id,self.token)
        if checkpoint_bootstrap is not None:args=(*args,checkpoint_bootstrap)
        self.process=ctx.Process(target=target,args=args,daemon=False)
        try:
            self.process.start()
            self.pidfd=os.pidfd_open(self.process.pid)
            child.close();listener.close()
            ready=_receive(self.pipe)
            expected=dict(schema_version=_SCHEMA,kind='ready',pid=self.process.pid,mode=mode,port=self.port,
                 store_sha256=_hash(_canonical(launch.validate())),build=list(runtime_build_pins()))
            if checkpoint_bootstrap is not None:expected['checkpoint_bridge_sha256']=checkpoint_bootstrap.sha256
            _need(ready==expected,
                 'Private server readiness differs from trusted launch.')
            self.identity=_identity(self.process,mode);_listener(self.identity.pid,self.port)
            self.probe()
        except BaseException:
            self.abort()
            raise
        finally:
            child.close();listener.close()

    def _alive(self):
        _need(self.pidfd is not None and self.identity==_identity(self.process,self.mode))
        poll=select.poll();poll.register(self.pidfd,select.POLLIN)
        _need(not poll.poll(0),'Owned server already exited.')
        _listener(self.identity.pid,self.port)

    def exchange(self,kind,value):
        self._alive();nonce=secrets.token_hex(16)
        _send(self.pipe,kind=kind,nonce=nonce,value=value)
        ans=_receive(self.pipe)
        _need(set(ans)=={'schema_version','kind','nonce','value'} and ans['kind']==kind and ans['nonce']==nonce,
              'Private serving channel proof differs.')
        if kind not in ('stop','abort'):self._alive()
        return ans['value']

    def probe(self):
        _need(self.exchange('probe',None)==dict(pid=self.identity.pid,mode=self.mode,port=self.port))
        return self.identity

    def authenticate(self):
        import httpx
        self._alive()
        client=httpx.Client(base_url=self.origin,headers={'X-Studio':'1'},trust_env=False,follow_redirects=False,timeout=20)
        try:
            response=client.post('/api/session',headers={'X-Launch':self.token})
            _need(response.status_code==200 and response.json()=={'ok':True})
            self.client=client
        except BaseException:
            client.close();raise

    def stop(self,value):
        # Stop only this exact owned process after an authenticated final
        # snapshot command. Exit must be observed on its retained kernel handle.
        self._alive()
        _need(not psutil.Process(self.identity.pid).children(recursive=True),
              'Original server still has an owned worker; no restart proof.')
        if self.client is not None:self.client.close();self.client=None
        answer=self.exchange('stop',value)
        self.process.join(_TIMEOUT)
        poll=select.poll();poll.register(self.pidfd,select.POLLIN)
        _need(self.process.exitcode==0 and not self.process.is_alive() and bool(poll.poll(0)),
              'Original owned server did not exit; no restart proof.')
        self.pipe.close()
        return answer

    def exited(self):
        if self.pidfd is None:return False
        poll=select.poll();poll.register(self.pidfd,select.POLLIN)
        return self.process.exitcode==0 and not self.process.is_alive() and bool(poll.poll(0))

    def abort(self):
        # Cleanup of this owned handle only, never a PID lookup/adoption. An
        # abort/terminate cannot become successful restart evidence.
        try:
            if self.client is not None:self.client.close();self.client=None
            if self.process.pid is not None and self.process.is_alive():
                self.process.terminate();self.process.join(5)
            self.pipe.close()
        finally:
            if self.pidfd is not None:os.close(self.pidfd);self.pidfd=None


@dataclass(frozen=True,slots=True,repr=False)
class ServingRestartEvidence:
    project_id:str
    source_binding_sha256:str
    epoch_binding_sha256:str
    checkpoint_sha256:str
    checkpoint_version:int
    registry_id:str
    before_sha256:str
    engine_sha256:str
    dependency_sha256:str
    old:ServingProcessIdentity
    new:ServingProcessIdentity
    store_sha256:str
    synthetic:bool

    @property
    def old_boot_id(self):return self.old.boot_id
    @property
    def new_boot_id(self):return self.new.boot_id
    @property
    def sha256(self):return _hash(_canonical(asdict(self)))


class TrustedServingSupervisor:
    """Live trusted owner of exact original and restarted native app processes.

    Call start only on a separately approved original host launch. A caller
    cannot adopt an existing PID, inject a target or restart a failed attempt.
    """
    def __init__(self,launch:ServingLaunchConfig):
        _need(type(launch) is ServingLaunchConfig and bool(launch.sources))
        self._lock=Lock();self._launch=launch;self._store=launch.validate()
        self._old=None;self._child=None;self._evidence=None;self._before=None;self._head=None;self._spent=False
        self._armed=None;self._record_attempted=False
        self._checkpoint_bootstrap=None;self._checkpoint_bootstrap_sha256=None;self._checkpoint_pin=None;self._checkpoint_blocked=False
        self._checkpoint_pending=None;self._checkpoint_request=None;self._checkpoint_next=None
        self._checkpoint_scope_reviews=set()

    def configure_checkpoint_bridge(self,*,pin,creation_result,staging_directory,expected_authorization_sha256):
        """Opt in before original launch; retains independently authorized file pin.

        This config performs no Library operation. The separately trusted host
        supplies original create receipt, initial external pin and authorization
        digest. Fresh exact owner-private ACL evidence is required per advance.
        """
        with self._lock:
            from .recovery_epoch_journal import _fixture_only_source
            _need(not self._spent and self._child is None and self._checkpoint_bootstrap is None)
            # The present native ACL verifier is an invented fixture only;
            # never infer actual owner-private authorization from metadata.
            for wrapper in self._launch.sources:
                _need(wrapper.base.fixture_only is True)
                _fixture_only_source(wrapper.base.source)
            bootstrap=_CheckpointBootstrap(pin,creation_result,staging_directory,expected_authorization_sha256)
            r=self._launch.recovery;p=bootstrap.staging_directory
            _need((pin.version,pin.checkpoint_sha256)==(r.initial_version,r.expected_initial_checkpoint_sha256)
                  and pin.directory_id=='personal-root:v1'
                  and all(not p.is_relative_to(root) and not root.is_relative_to(p)
                          for root in (self._launch.private_root,self._launch.storage)))
            self._checkpoint_bootstrap=bootstrap;self._checkpoint_bootstrap_sha256=bootstrap.sha256;self._checkpoint_pin=pin
            return True

    @property
    def checkpoint_pin(self):return self._checkpoint_pin

    @property
    def checkpoint_authorization_sha256(self):
        _need(self._checkpoint_bootstrap is not None)
        return self._checkpoint_bootstrap.expected_authorization_sha256

    @property
    def checkpoint_staging_directory(self):
        _need(self._checkpoint_bootstrap is not None)
        return self._checkpoint_bootstrap.staging_directory

    def _checkpoint_alive(self):
        _need(self._checkpoint_bootstrap is not None and self._checkpoint_pin is not None and not self._checkpoint_blocked
              and self._child is self._old and self._old is not None and self._evidence is None,
              'Original co-located checkpoint bridge is unavailable or spent.')
        _need(self._checkpoint_bootstrap.sha256==self._checkpoint_bootstrap_sha256)

    def _fixture_checkpoint_source(self,pending):
        from .recovery_epoch_journal import _fixture_only_source
        cards=[w for w in self._launch.sources if w.base.source.binding_sha256==pending.source_binding_sha256]
        _need(len(cards)==1 and cards[0].base.fixture_only is True,
              'Actual source checkpoint bridge requires authoritative ACL evidence; fixtures only here.')
        _fixture_only_source(cards[0].base.source)

    def _block_checkpoint(self):
        already_blocked=self._checkpoint_blocked
        self._checkpoint_blocked=True;self._checkpoint_pending=None
        self._checkpoint_request=None;self._checkpoint_next=None
        # Abort only this exact live private port (no new operation/retry).
        if not already_blocked and self._checkpoint_bootstrap is not None and self._child is self._old and self._old is not None:
            try:self._old.exchange('checkpoint_abort',None)
            except Exception:pass

    def abort_checkpoint(self):
        with self._lock:self._block_checkpoint()

    def pending_checkpoint(self):
        """Return the original parked app gate's typed metadata, not a request body."""
        from .recovery_host_runtime import PendingCheckpoint
        with self._lock:
            try:
                self._checkpoint_alive();_need(self._checkpoint_request is None)
                result=self._old.exchange('checkpoint_pending',None)
                _need(type(result) is dict and set(result)=={'kind','pending'} and result['kind']=='pending')
                pending=None if result['pending'] is None else PendingCheckpoint.read(result['pending'])
                if self._checkpoint_pending is not None:
                    _need(pending==self._checkpoint_pending,'Original pending checkpoint changed; no retry.')
                    self._fixture_checkpoint_source(pending)
                    return self._checkpoint_pending
                if pending is not None:
                    pin=self._checkpoint_pin
                    _need((pending.expected_version,pending.prior_checkpoint_sha256)==(pin.version,pin.checkpoint_sha256)
                          and pending.source_binding_sha256 in {w.base.source.binding_sha256 for w in self._launch.sources},
                          'Pending source or external head differs from trusted launch.')
                    self._fixture_checkpoint_source(pending)
                self._checkpoint_pending=pending
                return pending
            except BaseException as exc:
                self._block_checkpoint()
                if isinstance(exc,Exception):raise ValueError('native_checkpoint_bridge_blocked') from None
                raise

    def _prepared_checkpoint_pin(self,request,pending,prior):
        """Validate only the child-produced bounded canonical journal payload."""
        from .recovery_library_operator import PrivateLibraryPin
        from .recovery_checkpoint_mailbox import _read
        from .recovery_host_relay import HostRequest
        pin=self._checkpoint_pin
        _need(type(request) is HostRequest and request.step=='replace' and request.library_file_id==pin.library_file_id
              and request.expected_current_version==pin.version)
        path,st=_secure_path(Path(request.file),directory=False)
        folder,_=_secure_path(path.parent,directory=True)
        _need(st.st_nlink==1 and path.name==pin.basename and folder.parent==self.checkpoint_staging_directory
              and folder.name.startswith('one-replacement-'),
              'Child payload path disagrees with approved isolated staging directory.')
        raw=_read(path);old=RecoveryCheckpointJournal.read(prior.content);new=RecoveryCheckpointJournal.read(raw)
        _need(old.schema_version==new.schema_version=='recovery-checkpoint-journal.v2' and len(new.events)==len(old.events)+1
              and new.events[:-1]==old.events and (new.epoch_id,new.history_manifest_sha256,new.store_identity_sha256)==
                    (old.epoch_id,old.history_manifest_sha256,old.store_identity_sha256)
              and (new.events[-1].phase,new.events[-1].source_binding_sha256)==(pending.phase,pending.source_binding_sha256),
              'Child payload is not exactly one independently parked transition.')
        return PrivateLibraryPin(pin.library_file_id,pin.basename,pin.directory_id,pin.version+1,new.sha256)

    def _request_frame(self,result):
        from .recovery_host_relay import HostRequest
        _need(type(result) is dict and set(result)=={'kind','frame_b64'} and result['kind']=='call')
        return HostRequest.read(_unframe(result['frame_b64'],_REQUEST_FRAME_LIMIT))

    def begin_checkpoint(self,pending,*,prior_current_read,native_metadata,scope_evidence):
        """Prepare exactly the retained parked phase, from native connector reads.

        Returns a typed one-use replacement request. The caller invokes only
        this native Library call and returns the entire result.
        """
        from .recovery_host_runtime import PendingCheckpoint
        from .recovery_connector_adapter import PrivateCheckpointScopeEvidence
        from .recovery_library_operator import checked_current_read,verify_write_scope
        from .recovery_host_relay import _native_json_value
        with self._lock:
            try:
                self._checkpoint_alive()
                _need(type(pending) is PendingCheckpoint and pending is self._checkpoint_pending
                      and self._checkpoint_request is None and self._checkpoint_next is None
                      and type(scope_evidence) is PrivateCheckpointScopeEvidence
                      and scope_evidence.review_id not in self._checkpoint_scope_reviews)
                self._fixture_checkpoint_source(pending)
                # Consume retained pending before the first dispatch attempt.
                self._checkpoint_pending=None
                self._checkpoint_scope_reviews.add(scope_evidence.review_id)
                _need(type(prior_current_read) is dict and type(native_metadata) is dict)
                _native_json_value(prior_current_read);_native_json_value(native_metadata)
                _need(len(_canonical(prior_current_read))<=16*1024*1024 and len(_canonical(native_metadata))<=512*1024)
                pin=self._checkpoint_pin;prior=checked_current_read(prior_current_read,pin)
                def scope(p,f):
                    return p==pin and f==prior.content_file_id and scope_evidence.verify(p,prior,native_metadata,
                                      expected_authorization_sha256=self.checkpoint_authorization_sha256) is True
                verify_write_scope(pin,prior,creation_result=self._checkpoint_bootstrap.creation_result,
                                   metadata=native_metadata,current_private_scope=scope)
                result=self._old.exchange('checkpoint_begin',dict(pending=asdict(pending),prior_current_read=prior_current_read,
                             native_metadata=native_metadata,scope_evidence=asdict(scope_evidence)))
                request=self._request_frame(result)
                self._checkpoint_next=self._prepared_checkpoint_pin(request,pending,prior)
                self._checkpoint_request=request
                return request
            except BaseException as exc:
                self._block_checkpoint()
                if isinstance(exc,Exception):raise ValueError('native_checkpoint_bridge_blocked') from None
                raise

    def accept_checkpoint_result(self,request,native_result):
        """Consume the exact current native call result, not a selected subset.

        Replacement leads to exactly the original unversioned current read;
        only verified readback advances this parent's pin. No result replay.
        """
        from .recovery_host_relay import HostRequest
        from .recovery_library_operator import PrivateLibraryPin,checked_current_read
        with self._lock:
            try:
                self._checkpoint_alive()
                _need(type(request) is HostRequest and request is self._checkpoint_request
                      and type(native_result) is dict and type(self._checkpoint_next) is PrivateLibraryPin)
                self._checkpoint_request=None
                next_pin=self._checkpoint_next
                if request.step=='read':checked_current_read(native_result,next_pin)
                # Native tool result is opaque exact JSON inside relay frame.
                result=self._old.exchange('checkpoint_result',dict(frame_b64=_frame(request.result_bytes(native_result),
                                                                                      _NATIVE_FRAME_LIMIT)))
                if request.step=='replace':
                    following=self._request_frame(result)
                    _need(following.step=='read' and following.nonce==request.nonce
                          and following.library_file_id==request.library_file_id and following.args==next_pin.read_args())
                    self._checkpoint_request=following
                    return following
                _need(request.step=='read' and type(result) is dict and set(result)=={'kind','pin'} and result['kind']=='done'
                      and type(result['pin']) is dict and set(result['pin'])==set(PrivateLibraryPin.__dataclass_fields__))
                returned=PrivateLibraryPin(**result['pin'])
                _need(returned==next_pin)
                self._checkpoint_pin=returned;self._checkpoint_next=None
                return returned
            except BaseException as exc:
                self._block_checkpoint()
                if isinstance(exc,Exception):raise ValueError('native_checkpoint_bridge_blocked') from None
                raise

    def start(self):
        with self._lock:
            from .recovery_epoch_journal import _fixture_only_source
            _need(not self._spent and self._child is None and self._old is None)
            # The current co-located bridge has invented ACL evidence only.
            # A real source remains unsupported rather than running an
            # unserviceable app or accepting synthetic proof as authorization.
            for wrapper in self._launch.sources:
                _need(wrapper.base.fixture_only is True,
                      'Actual native host requires authoritative current ACL evidence, not fixture proof.')
                _fixture_only_source(wrapper.base.source)
            if self._checkpoint_bootstrap is not None:
                _need(self._checkpoint_bootstrap.sha256==self._checkpoint_bootstrap_sha256)
            self._spent=True
            child=_OwnedChild(target=_serving_child,launch=self._launch,mode='original',project_id=None,
                              checkpoint_bootstrap=self._checkpoint_bootstrap)
            try:child.authenticate()
            except BaseException:child.abort();raise
            self._old=self._child=child
            return child.client

    @property
    def client(self):
        _need(self._child is not None and self._child.client is not None)
        return self._child.client

    def current_boot_id(self):
        with self._lock:
            _need(self._child is not None)
            return self._child.probe().boot_id

    def verify_client(self,client):
        with self._lock:
            try:
                _need(self._child is not None and client is self._child.client and not client.is_closed
                      and str(client.base_url).rstrip('/')==self._child.origin)
                self._child.probe()
                return True
            except (ValueError,TypeError,AttributeError,OSError,EOFError,psutil.Error):return False

    def _scope(self,*,project_id,source_binding_sha256,epoch_binding_sha256,checkpoint_sha256,checkpoint_version,
               registry_id,engine_sha256,dependency_sha256,current_journal):
        b=self._launch.recovery.binding
        _need((epoch_binding_sha256,registry_id,engine_sha256,dependency_sha256)==
              (b.sha256,b.registry_id,b.engine_sha256,b.dependency_sha256)
              and type(current_journal) is RecoveryCheckpointJournal and checkpoint_sha256==current_journal.sha256
              and (current_journal.epoch_id,current_journal.history_manifest_sha256,current_journal.store_identity_sha256)==
                  (b.epoch_id,b.manifest_sha256,b.sha256)
              and current_journal.events and current_journal.events[-1].phase=='final_committed'
              and current_journal.events[-1].source_binding_sha256==source_binding_sha256
              and _store_pin(self._launch.registry_config)==self._store
              and runtime_build_pins()==(b.engine_sha256,b.dependency_sha256))
        return _status_args(project_id,source_binding_sha256,checkpoint_version,current_journal)

    def _validate_snapshot(self,child,args,raw):
        expected=_decode_status(args);j=expected['current_journal'];b=self._launch.recovery.binding
        keys={'schema_version','mode','project_id','source_binding_sha256','current_version','checkpoint_sha256',
              'epoch_binding_sha256','registry_id','intake_id','confirmation_id','final_id','engine_sha256','dependency_sha256',
              'final_receipt_sha256','frozen_sha256','synthetic'}
        _need(type(raw) is dict and set(raw)==keys and raw['schema_version']=='recovery-serving-publication.v1'
              and raw['mode']==child.mode and raw['project_id']==expected['project_id']
              and raw['source_binding_sha256']==expected['source_binding_sha256'] and raw['current_version']==expected['current_version']
              and (raw['checkpoint_sha256'],raw['epoch_binding_sha256'],raw['registry_id'],raw['intake_id'],raw['confirmation_id'],raw['final_id'],
                   raw['engine_sha256'],raw['dependency_sha256'])==(j.sha256,b.sha256,b.registry_id,b.intake_id,b.confirmation_id,b.final_id,b.engine_sha256,b.dependency_sha256)
              and raw['final_receipt_sha256']==j.events[-1].evidence_sha256 and type(raw['synthetic']) is bool)
        _digest(raw['frozen_sha256'])
        return raw

    def _snapshot(self,child,args):return self._validate_snapshot(child,args,child.exchange('snapshot',args))

    def _inventory(self,child,args,*,prediction_id=None,input_sha256=None,input_kind=None):
        value=child.exchange('inventory',dict(status=args,prediction_id=prediction_id,input_sha256=input_sha256,input_kind=input_kind))
        _need(type(value) is dict and set(value)=={'snapshot','ids','record'} and type(value['ids']) is list
              and len(value['ids'])<=50000 and all(_id(v) for v in value['ids'])
              and sorted(set(value['ids']))==value['ids'])
        snap=self._validate_snapshot(child,args,value['snapshot']);record=value['record']
        if prediction_id is None:_need(record is None)
        else:
            _need(type(record) is dict and set(record)=={'id','digest','input_sha256','input_kind','rows'}
                  and (record['id'],record['input_sha256'],record['input_kind'])==(prediction_id,input_sha256,input_kind)
                  and record['id'] in value['ids'] and _digest(record['digest'])
                  and type(record['rows']) is int and 0<record['rows']<=50000)
        return snap,tuple(value['ids']),record

    def verify_current_serving(self,**pins):
        with self._lock:
            try:
                _need(self._child is self._old and self._old is not None and self._evidence is None)
                self._snapshot(self._old,self._scope(**pins))
                return True
            except (ValueError,TypeError,AttributeError,OSError,EOFError,psutil.Error):return False

    def arm_prediction_observation(self,*,client,input_sha256,input_kind,**pins):
        """Consume this observation slot before the original HTTP prediction.

        A timeout, exception or lost response must not permit a second submit.
        This is a supervisor check, not a new app prediction API or data read.
        """
        with self._lock:
            _need(self._armed is None and self._before is None and self._child is self._old
                  and self._old is not None and client is self._old.client and not client.is_closed
                  and str(client.base_url).rstrip('/')==self._old.origin
                  and input_kind in ('flat_feature_csv','bundle_fact_csv'))
            # Mark consumed before any further host check; no rearm after an
            # uncertain status or HTTP submission.
            self._armed=()
            args=self._scope(**pins);snap,ids,_=self._inventory(self._old,args)
            self._armed=(_digest(input_sha256),input_kind,args,snap,ids)
            return True

    def record_observation(self,before,*,client,**pins):
        from .recovery_publication_backup import PreRestartObservation
        with self._lock:
            _need(type(before) is PreRestartObservation and self._before is None and not self._record_attempted
                  and type(self._armed) is tuple and len(self._armed)==5 and self._child is self._old
                  and self._old is not None and client is self._old.client and not client.is_closed
                  and str(client.base_url).rstrip('/')==self._old.origin)
            self._record_attempted=True
            args=self._scope(**pins)
            snap,ids,record=self._inventory(self._old,args,prediction_id=before.prediction_id,
                                input_sha256=before.prediction_input_sha256,input_kind=before.prediction_input_kind)
            _need((before.prediction_input_sha256,before.prediction_input_kind,args,snap,before.prediction_ids_before)==self._armed
                  and before.checkpoint_version==args['current_version']
                  and set(ids)==set(before.prediction_ids_before)|{before.prediction_id}
                  and before.prediction_id not in before.prediction_ids_before
                  and (record['digest'],record['rows'])==(before.prediction_record_sha256,before.prediction_rows),
                  'Observed prediction differs from the one consumed submission.')
            _need((before.project_id,before.source_binding_sha256,before.final_receipt_sha256,before.frozen_sha256,before.synthetic,before.boot_id)==
                  (snap['project_id'],snap['source_binding_sha256'],snap['final_receipt_sha256'],snap['frozen_sha256'],snap['synthetic'],self._old.identity.boot_id))
            self._before=before;self._head=(args,pins['current_journal'],snap,ids,record)
        return True

    def restart_publication(self,*,before,current_journal,current_version):
        with self._lock:
            _need(self._before is before and self._head is not None and self._child is self._old
                  and self._old is not None and self._evidence is None)
            args,j,snap,ids,record=self._head
            _need(current_journal==j and current_version==args['current_version'])
            if self._checkpoint_bootstrap is not None:
                _need(not self._checkpoint_blocked and self._checkpoint_pending is None and self._checkpoint_request is None
                      and self._checkpoint_next is None and (self._checkpoint_pin.version,self._checkpoint_pin.checkpoint_sha256)==
                        (current_version,j.sha256), 'Original co-located checkpoint bridge has unresolved state.')
            prediction=dict(prediction_id=before.prediction_id,input_sha256=before.prediction_input_sha256,
                            input_kind=before.prediction_input_kind)
            _need(self._inventory(self._old,args,**prediction)==(snap,ids,record))
            # No restart on any failed or uncertain stop or startup. Once old
            # child exit has been attempted, this supervisor cannot retry.
            old=self._old;self._child=None
            _need(old.stop(args)==snap and old.exited(),'Original serving process exit not witnessed.')
            readonly=self._launch.publication_only(journal=j,version=current_version)
            _need(readonly.validate()==self._store)
            new=_OwnedChild(target=_serving_child,launch=readonly,mode='publication_only',project_id=before.project_id)
            try:
                _need(old.exited() and old.identity!=new.identity and old.identity.boot_id!=new.identity.boot_id)
                new.authenticate()
                _need(self._inventory(new,args,**prediction)==(snap|{'mode':'publication_only'},ids,record))
                b=self._launch.recovery.binding
                evidence=ServingRestartEvidence(before.project_id,before.source_binding_sha256,b.sha256,j.sha256,
                    current_version,b.registry_id,before.sha256,b.engine_sha256,b.dependency_sha256,old.identity,new.identity,
                    _hash(_canonical(self._store)),before.synthetic)
                self._child=new;self._evidence=evidence
                return evidence
            except BaseException:
                new.abort();raise

    def verify_restart(self,evidence,*,project_id,source_binding_sha256,epoch_binding_sha256,checkpoint_sha256,
                       checkpoint_version,registry_id,old_boot_id,new_boot_id,engine_sha256,dependency_sha256,before_sha256):
        with self._lock:
            try:
                _need(type(evidence) is ServingRestartEvidence and evidence is self._evidence and self._head is not None
                      and self._old.exited() and self._child is not None and self._child is not self._old
                      and evidence.old==self._old.identity and evidence.new==self._child.probe()
                      and (project_id,source_binding_sha256,epoch_binding_sha256,checkpoint_sha256,checkpoint_version,
                           registry_id,old_boot_id,new_boot_id,engine_sha256,dependency_sha256,before_sha256)==
                          (evidence.project_id,evidence.source_binding_sha256,evidence.epoch_binding_sha256,evidence.checkpoint_sha256,
                           evidence.checkpoint_version,evidence.registry_id,evidence.old_boot_id,evidence.new_boot_id,
                           evidence.engine_sha256,evidence.dependency_sha256,evidence.before_sha256)
                      and _store_pin(self._launch.registry_config)==self._store
                      and runtime_build_pins()==(engine_sha256,dependency_sha256))
                args,_,snap,ids,record=self._head
                _need(self._inventory(self._child,args,prediction_id=self._before.prediction_id,
                      input_sha256=self._before.prediction_input_sha256,input_kind=self._before.prediction_input_kind)==
                      (snap|{'mode':'publication_only'},ids,record))
                return True
            except (ValueError,TypeError,AttributeError,OSError,EOFError,psutil.Error):return False

    def close(self):
        """Abort owned handles; never turn cleanup into restart evidence."""
        with self._lock:
            self._evidence=None;self._before=None;self._head=None;self._spent=True
            children={c for c in (self._child,self._old) if c is not None}
            self._child=None;self._old=None
            for c in children:c.abort()
