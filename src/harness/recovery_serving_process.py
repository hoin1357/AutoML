"""Owned POSIX Studio serving-process restart proof (no automatic launch).

A trusted host must explicitly start the original native app through this
supervisor. This is not a retrospective PID-adoption tool. Only owned process
handles, a private inherited challenge channel and an actual loopback listener
can establish the old/new server identity. No connector, publisher or evaluator
body is opened here. Existing approved runtime/registry and independent journal
readback are still required. Loss of this live supervisor loses restart proof.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass,replace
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
_LIMIT=6*1024*1024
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


def _serving_child(pipe,listener,launch,mode,project_id,token):
    """Fixed trusted spawn target. Only metadata enters the live IPC protocol."""
    import uvicorn
    from .recovery_host_runtime import build_recovery_studio_host,current_serving_snapshot
    host=build_recovery_studio_host(registry_config=launch.registry_config,recovery=launch.recovery,
            private_root=launch.private_root,storage=launch.storage,sources=launch.sources,mode=mode,
            origin=f'http://127.0.0.1:{listener.getsockname()[1]}',token=token,project_id=project_id,
            enable_live_sources=launch.enable_live_sources)
    pin=launch.validate()
    server=uvicorn.Server(uvicorn.Config(host.app,log_level='warning',access_log=False,timeout_graceful_shutdown=10))
    thread=Thread(target=lambda:server.run(sockets=[listener]),daemon=True);thread.start()
    try:
        until=monotonic()+_TIMEOUT
        while not server.started and thread.is_alive() and monotonic()<until:sleep(.02)
        _need(server.started and thread.is_alive(),'Native app did not start.')
        _send(pipe,kind='ready',pid=os.getpid(),mode=mode,port=listener.getsockname()[1],
              store_sha256=_hash(_canonical(pin)),build=list(runtime_build_pins()))
        seen=set()
        while True:
            if not pipe.poll(.2):
                if not thread.is_alive():return
                continue
            req=_receive(pipe,1)
            _need(set(req)=={'schema_version','kind','nonce','value'} and req['kind'] in ('probe','snapshot','inventory','stop','abort')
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
            else:
                snapshot=current_serving_snapshot(host,**_decode_status(value))
                answer=asdict(snapshot)
            _send(pipe,kind=kind,nonce=req['nonce'],value=answer)
            if kind in ('stop','abort'):break
    finally:
        server.should_exit=True
        thread.join(_TIMEOUT)
        listener.close();pipe.close()
        _need(not thread.is_alive(),'Owned Studio server did not exit.')


class _OwnedChild:
    """Only this supervisor-created handle may establish or stop a server."""
    def __init__(self,*,target,launch,mode,project_id):
        _need(os.name=='posix' and hasattr(os,'pidfd_open') and Path('/proc/self/stat').is_file(),
              'Require POSIX/Linux owned process identity and exit handle.')
        ctx=mp.get_context('spawn');parent,child=ctx.Pipe(duplex=True)
        listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        listener.bind(('127.0.0.1',0));listener.listen(32)
        self.port=listener.getsockname()[1];self.mode=mode;self.origin=f'http://127.0.0.1:{self.port}'
        self.token=secrets.token_urlsafe(32);self.pipe=parent;self.client=None;self.pidfd=None
        self.process=ctx.Process(target=target,args=(child,listener,launch,mode,project_id,self.token),daemon=False)
        try:
            self.process.start()
            self.pidfd=os.pidfd_open(self.process.pid)
            child.close();listener.close()
            ready=_receive(self.pipe)
            _need(ready==dict(schema_version=_SCHEMA,kind='ready',pid=self.process.pid,mode=mode,port=self.port,
                 store_sha256=_hash(_canonical(launch.validate())),build=list(runtime_build_pins())),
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

    def start(self):
        with self._lock:
            _need(not self._spent and self._child is None and self._old is None)
            self._spent=True
            child=_OwnedChild(target=_serving_child,launch=self._launch,mode='original',project_id=None)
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
