"""Private reference-only retention for an approved bundle's optional new-fact input.

Never exposes a snapshot/download API. No training fact, labels, archive, derived
rows or held memberships in the files. Only the evaluator retains the already
approved static reference members from its original successful intake. A caller
of the packer must independently verify the source/claim, original role decisions,
one Final receipt and frozen model first. No network, refit or score capability.
"""
from dataclasses import dataclass
from io import BytesIO
import os
import stat
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_STORED

from harness._artifact_io import sha256
from .app_evaluator_process import _write_once
from .declarative_bundle_zip import extract_bundle_zip
from .declarative_bundle_actual_custody import BundleSourceReceipt
from .declarative_limits import MAX_DATA_BYTES


def _need(value):
    if not value:
        raise ValueError("bundle_reference_snapshot_unverified")


@dataclass(frozen=True,slots=True,repr=False)
class _References:
    receipt_sha256: str
    blobs: tuple[bytes,...]

    def __reduce_ex__(self, protocol):
        raise TypeError("evaluator_only_lookup_snapshots")


def _refs(r):
    _need(type(r) is BundleSourceReceipt)
    r.__post_init__()
    refs=r.members[1:]
    _need(1<=len(refs)<=2 and tuple(x.member for x in refs)==tuple(s.member for s in r.join.steps))
    return refs


def extract_reference_snapshot(raw_archive, *, binding, source_receipt, ignored_members):
    r=source_receipt
    refs=_refs(r)
    names=tuple(j.lookup_member for j in binding.join_plan.joins)
    _need(binding.binding_sha256==r.binding.planning_binding_sha256 and binding.source_binding_sha256==r.source.binding_sha256
          and r.members[0].member==binding.bundle_descriptor.fact.member and names==tuple(x.member for x in refs)
          and type(raw_archive) is bytes and 0<len(raw_archive)<=MAX_DATA_BYTES and sha256(raw_archive)==r.raw_sha256)
    payload=extract_bundle_zip(raw_archive,fact_member=r.members[0].member,lookup_members=names,ignored_members=ignored_members)
    _need(all(payload.member_sha256[x.member]==x.raw_sha256 for x in r.members))
    return _References(r.receipt_sha256,tuple(payload.members[x.member] for x in refs))


def _path(root,i):
    # No archive member string is a filesystem path; use private, bounded ordinals.
    return Path(root)/('reference-'+str(i)+'.snapshot')


def store_reference_snapshot(evaluator_dir,snapshot,*,source_receipt):
    refs=_refs(source_receipt)
    _need(type(snapshot) is _References and snapshot.receipt_sha256==source_receipt.receipt_sha256
          and type(snapshot.blobs) is tuple and len(refs)==len(snapshot.blobs))
    for r,blob in zip(refs,snapshot.blobs,strict=True):
        _need(type(blob) is bytes and 0<len(blob)<=MAX_DATA_BYTES and sha256(blob)==r.raw_sha256)
    for i,blob in enumerate(snapshot.blobs):
        _write_once(_path(evaluator_dir,i),blob)


def _read_reference(root,i,r):
    with os.fdopen(os.open(_path(root,i),os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno())
        _need(stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid() and st.st_nlink==1 and not st.st_mode&0o077
              and 0<st.st_size<=MAX_DATA_BYTES)
        blob=f.read(st.st_size+1)
        _need(len(blob)==st.st_size and sha256(blob)==r.raw_sha256)
        return blob


def reference_snapshot_available(root,receipt):
    try:
        return all(bool(_read_reference(root,i,r)) for i,r in enumerate(_refs(receipt)))
    except (OSError,ValueError):
        return False


def pack_new_fact(evaluator_dir, source_receipt, new_fact):
    refs=_refs(source_receipt)
    _need(type(new_fact) is bytes and 0<len(new_fact)<=MAX_DATA_BYTES and sha256(new_fact)!=source_receipt.members[0].raw_sha256)
    files=[(source_receipt.members[0].member,new_fact)]
    size=len(new_fact)
    for i,r in enumerate(refs):
        blob=_read_reference(evaluator_dir,i,r)
        size+=len(blob)
        _need(size<=MAX_DATA_BYTES)
        files.append((r.member,blob))
    out=BytesIO()
    with ZipFile(out,"w",allowZip64=False) as z:
        for name,data in files:
            entry=ZipInfo(name,date_time=(2000,1,1,0,0,0))
            entry.compress_type=ZIP_STORED
            z.writestr(entry,data)
    _need(out.tell()<=MAX_DATA_BYTES)
    return out.getvalue()
