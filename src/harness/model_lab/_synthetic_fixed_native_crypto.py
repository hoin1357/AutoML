"""Explicit native synthetic-fixture Ed25519 backend; no ambient discovery or fallback."""
import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess

from harness.contracts.common import canonical_json

_NODE=Path("C:/Program Files/nodejs/node.exe")
_NODE_SHA256="d14ba95cdce1ef7dc9ad3ac74949ca5db38b27378ee30f30a23cf26f9e875a11"
_JS=r"""
'use strict';
const fs=require('node:fs'), crypto=require('node:crypto');
const x=JSON.parse(fs.readFileSync(0,'utf8'));
const prefix=Buffer.from('302a300506032b6570032100','hex');
const input=Buffer.from(x.data,'base64');
if (!input.length || input.length>18000) process.exit(2);
if (x.mode==='fixture_signature') {
  const {publicKey,privateKey}=crypto.generateKeyPairSync('ed25519');
  const der=publicKey.export({type:'spki',format:'der'});
  if (der.length!==44 || !der.subarray(0,12).equals(prefix)) process.exit(2);
  process.stdout.write(JSON.stringify({raw:der.subarray(12).toString('base64'),
    signature:crypto.sign(null,input,privateKey).toString('base64')}));
} else if (x.mode==='verify') {
  const publicRaw=Buffer.from(x.raw,'base64'), signature=Buffer.from(x.signature,'base64');
  if (publicRaw.length!==32 || signature.length!==64) process.exit(2);
  const key=crypto.createPublicKey({key:Buffer.concat([prefix,publicRaw]),type:'spki',format:'der'});
  if (!crypto.verify(null,input,key,signature)) process.exit(2);
  process.stdout.write('VERIFIED');
} else process.exit(2);
"""


def _require(ok):
    if not ok:
        raise PermissionError("pinned_windows_fixture_crypto_unavailable")


@contextmanager
def _node():
    from harness.studio_win_file_identity import open_read,path_identity,stream_identity
    _require(os.name=="nt" and _NODE.resolve(strict=True)==_NODE)
    with open_read(_NODE) as stream:
        identity=stream_identity(stream)
        _require(identity==path_identity(_NODE))
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
        _require(digest==_NODE_SHA256 and stream_identity(stream)==identity)
        try:
            yield _NODE
        finally:
            _require(_NODE.resolve(strict=True)==_NODE and path_identity(_NODE)==stream_identity(stream)==identity)


def _b64(value):
    return base64.b64encode(value).decode("ascii")


def _call(mode,data,**extra):
    _require(type(data) is bytes and 0<len(data)<=18_000)
    with _node() as node:
        done=subprocess.run([str(node),"-e",_JS],executable=str(node),cwd=node.parent,check=False,
            env={key:os.environ[key] for key in ("SYSTEMROOT","WINDIR") if key in os.environ},
            input=canonical_json({"mode":mode,"data":_b64(data),**extra}),capture_output=True,timeout=7)
    _require(done.returncode==0 and not done.stderr and len(done.stdout)<=1024)
    return done.stdout


def fixture_proof(data):
    # Never return a private key. The entire key lifetime is the fixture-only Node process.
    response=json.loads(_call("fixture_signature",data))
    _require(set(response)=={"raw","signature"})
    public,signature=(base64.b64decode(response[k],validate=True) for k in ("raw","signature"))
    _require(len(public)==32 and len(signature)==64)
    return public,signature


def verify(public,data,signature):
    _require(_call("verify",data,raw=_b64(public),signature=_b64(signature))==b"VERIFIED")
