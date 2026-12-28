"""Versioned native loop *launch* authorities, in the existing shared custody stores.

The committed source receipt and the collision namespace are not versioned away.
A registry claim releases research on Search only. No persistent object can
replace the original relay, controller or one-use evaluator to authorize a score.
"""
from dataclasses import asdict, dataclass
import secrets
from uuid import uuid4

from harness import _llm_json
from harness.assessment_host import AssessmentHostRegistry, _digest, _hex
from harness.combined_assessment_authority import _reject_registry_source_overlap
from harness.contracts.common import canonical_json, canonical_sha256
from harness.evaluator_reservation import CustodyContext
from .declarative_equivalence_custody import EquivalenceIntakeBinding, EquivalenceSourceReceipt, equivalence_source_receipt_from_json
from .declarative_bundle_actual_custody import BundleSourceReceipt, bundle_source_receipt_from_json, verify_bundle_receipt, verify_bundle_planning_lineage
from .declarative_equivalence_registry import _evaluation_fresh, _fixture_status

_FLAT = "prospective-equivalence-loop-assessment-host.v2"
_BUNDLE = "prospective-bundle-loop-assessment-host.v2"
_COLS = "draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id"


def _need(ok):
    if not ok:
        raise ValueError("native_loop_registry_scope")


def _protocol(bundle):
    from harness.broker import dot_native_loop_transport as p
    if bundle:
        return p.BundleLoopPlanningScope, p.DotBundleLoopTransport, 3
    return p.EquivalenceLoopPlanningScope, p.DotEquivalenceLoopTransport, 2


@dataclass(frozen=True, slots=True, repr=False)
class NativeLoopHostAuthority:
    schema_version: str
    draft_id: str
    project_id: str
    receipt: object
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    planning_sha256: str
    planning_binding_sha256: str
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    original_max_calls: int
    original_max_seconds: int | float
    max_response_bytes: int
    admission_calls: int
    fixture_only: bool

    def __post_init__(self):
        _need(self.schema_version in (_FLAT,_BUNDLE))
        for x in (self.draft_id,self.project_id,self.intake_store_id,self.confirmation_store_id,self.final_store_id):
            _hex(x,32)
        for d in (self.planning_sha256,self.planning_binding_sha256,self.accepted_goal_sha256,self.approved_scope_sha256):
            _digest(d)
        bundle = self.schema_version == _BUNDLE
        r = self.receipt
        _need(type(r) is (BundleSourceReceipt if bundle else EquivalenceSourceReceipt) and r.store_id==self.intake_store_id
              and len({self.intake_store_id,self.confirmation_store_id,self.final_store_id})==3
              and self.fixture_only is _fixture_status(r.source))
        r.__post_init__()
        t,_,n = _protocol(bundle)
        descriptor = r.binding.metadata_sha256 if bundle else r.binding.descriptor_sha256
        scope = t(r.source.binding_sha256,descriptor,self.accepted_goal_sha256,self.approved_scope_sha256,self.model,
                  self.effort,self.original_max_calls,self.original_max_seconds,self.max_response_bytes)
        _need(scope.planning_sha256==self.planning_sha256 and type(self.admission_calls) is int and self.admission_calls==n
              and (not bundle or r.binding.planning_binding_sha256==self.planning_binding_sha256))

    authority_sha256 = property(lambda self: canonical_sha256(asdict(self)))
    search_sha256 = property(lambda self: self.receipt.search_sha256)
    holdout_sha256 = property(lambda self: self.receipt.holdout_sha256)
    holdout_alias_digests = property(lambda self: self.receipt.holdout_alias_digests)


@dataclass(frozen=True, slots=True, repr=False)
class NativeLoopClaimedHost:
    handle: str
    claim_id: str
    authority: NativeLoopHostAuthority
    intake_ledger: object
    confirmation_ledger: object
    custody: CustodyContext

    authority_sha256 = property(lambda self: self.authority.authority_sha256)
    def verify_source(self):
        return _verify_receipt(self.intake_ledger,self.authority.receipt)


@dataclass(frozen=True, slots=True, repr=False)
class NativeLoopPublicationIdentity:
    authority: NativeLoopHostAuthority
    claim_id: str


def native_loop_known_source_keys(a):
    _need(type(a) is NativeLoopHostAuthority)
    r = a.receipt
    keys = r.binding._keys() if a.schema_version==_BUNDLE else r.source._keys()
    return keys | {"content:"+d for d in r.content_digests}


def _stored_loop(row):
    raw = row[4].encode()
    _need(0 < len(raw) <= 1024**2)
    d = _llm_json.loads(raw)
    _need(d["schema_version"] in (_FLAT,_BUNDLE))
    parser = bundle_source_receipt_from_json if d["schema_version"]==_BUNDLE else equivalence_source_receipt_from_json
    d["receipt"] = parser(canonical_json(d["receipt"]))
    a = NativeLoopHostAuthority(**d)
    _need(canonical_json(asdict(a))==raw and row[:4]==(a.draft_id,a.project_id,a.receipt.receipt_sha256,a.authority_sha256)
          and row[5] in ("registered","claimed") and (row[5]=="claimed")== (row[6] is not None))
    if row[6] is not None: _hex(row[6],32)
    return a,row[5],row[6]


def _lookup(db,handle):
    row = db.execute(f"SELECT {_COLS} FROM authorities WHERE handle=?",(_digest(handle),)).fetchone()
    _need(row is not None)
    return _stored_loop(row)


def _verify_receipt(ledger,r):
    if type(r) is BundleSourceReceipt:
        return verify_bundle_receipt(ledger,r)
    _need(type(r) is EquivalenceSourceReceipt)
    return ledger.verify_equivalence_receipt(r)


def _check(reg,a):
    _need(type(reg) is AssessmentHostRegistry and type(a) is NativeLoopHostAuthority)
    reg._verify_store_identities()
    _need((a.intake_store_id,a.confirmation_store_id,a.final_store_id)==tuple(l.store_id for l in reg._ledgers())
          and _verify_receipt(reg._intake,a.receipt)==a.receipt.receipt_sha256)


def register_native_loop(registry,*,draft_id,project_id,receipt,planning_session,expected_binding_sha256):
    _need(type(registry) is AssessmentHostRegistry and type(receipt) in (BundleSourceReceipt,EquivalenceSourceReceipt))
    bundle = type(receipt) is BundleSourceReceipt
    scope_type,relay_type,n = _protocol(bundle)
    relay = planning_session
    _need(type(relay) is relay_type and type(relay.scope) is scope_type)
    relay.check_live()
    b = relay.require_verified_binding(_digest(expected_binding_sha256))
    s = relay.scope
    _need(b.scope==s and b.binding_sha256==expected_binding_sha256 and relay.calls_consumed==n and relay.remaining_calls>=5
          and s.source_binding_sha256==receipt.source.binding_sha256)
    if bundle:
        verify_bundle_planning_lineage(receipt,relay.source,b)
    else:
        _need(receipt.binding==EquivalenceIntakeBinding.from_planning(relay.source,b))
    a = NativeLoopHostAuthority(_BUNDLE if bundle else _FLAT,draft_id,project_id,receipt,*(l.store_id for l in registry._ledgers()),
            s.planning_sha256,expected_binding_sha256,s.accepted_goal_sha256,s.approved_scope_sha256,s.model,s.effort,
            s.max_calls,s.max_seconds,s.max_response_bytes,n,_fixture_status(receipt.source))
    handle = secrets.token_hex(32)
    with registry._transaction(True) as db:
        _check(registry,a)
        with _evaluation_fresh(registry,receipt.source.family,native_loop_known_source_keys(a)):
            _need(not db.execute("SELECT 1 FROM authorities WHERE draft_id IN (?,?) OR project_id IN (?,?) OR source_receipt=?",
                    (draft_id,project_id,draft_id,project_id,receipt.receipt_sha256)).fetchone())
            _reject_registry_source_overlap(db,a)
            relay.check_live()
            db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)",(handle,draft_id,project_id,
                       receipt.receipt_sha256,a.authority_sha256,canonical_json(asdict(a)).decode()))
            db.commit()
    with registry._transaction(False) as db: _need(_lookup(db,handle)==(a,"registered",None))
    return {"handle":handle,"status":"registered"}


def claim_native_loop(registry,handle,*,draft_id,project_id,search_sha256,approved_scope_sha256):
    _need(type(registry) is AssessmentHostRegistry)
    claim_id = uuid4().hex
    with registry._transaction(True) as db:
        a,status,_ = _lookup(db,handle)
        _need(status=="registered" and (draft_id,project_id,search_sha256,approved_scope_sha256)==(
            a.draft_id,a.project_id,a.search_sha256,a.approved_scope_sha256))
        _check(registry,a)
        with _evaluation_fresh(registry,a.receipt.source.family,native_loop_known_source_keys(a)):
            _reject_registry_source_overlap(db,a,exclude_handle=handle)
            db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?",(claim_id,handle))
            db.commit()
    _need(verify_native_loop_claim(registry,handle,claim_id,a.authority_sha256)==a)
    src=a.receipt.source
    return NativeLoopClaimedHost(handle,claim_id,a,registry._intake,registry._confirmation,
            CustodyContext(registry._final,src.family,src.edition,src.aliases,a.holdout_alias_digests))


def verify_native_loop_claim(registry,handle,claim_id,authority_sha256):
    _need(type(registry) is AssessmentHostRegistry)
    _hex(claim_id,32); _digest(authority_sha256)
    with registry._transaction(False) as db: a,status,c = _lookup(db,handle)
    _need((status,c,a.authority_sha256)==("claimed",claim_id,authority_sha256))
    _check(registry,a)
    return a


def native_loop_claimed_for_publication(registry,project_id):
    _need(type(registry) is AssessmentHostRegistry)
    _hex(project_id,32)
    with registry._transaction(False) as db:
        row = db.execute("SELECT handle FROM authorities WHERE project_id=?",(project_id,)).fetchone()
        _need(row is not None)
        a,status,c = _lookup(db,row[0])
    _need(a.project_id==project_id and status=="claimed")
    _check(registry,a)
    return NativeLoopPublicationIdentity(a,c)


def register_bundle_loop(registry,**kwargs):
    _need(type(kwargs.get("receipt")) is BundleSourceReceipt)
    return register_native_loop(registry,**kwargs)


def register_equivalence_loop(registry,**kwargs):
    _need(type(kwargs.get("receipt")) is EquivalenceSourceReceipt)
    return register_native_loop(registry,**kwargs)


def _typed_claim(registry,handle,tag,kwargs):
    _need(type(registry) is AssessmentHostRegistry)
    with registry._transaction(False) as db: a,_,_ = _lookup(db,handle)
    _need(a.schema_version==tag)
    return claim_native_loop(registry,handle,**kwargs)


def claim_bundle_loop(registry,handle,**kwargs):
    return _typed_claim(registry,handle,_BUNDLE,kwargs)


def claim_equivalence_loop(registry,handle,**kwargs):
    return _typed_claim(registry,handle,_FLAT,kwargs)


def bundle_loop_claimed_for_publication(registry,project_id):
    saved = native_loop_claimed_for_publication(registry,project_id)
    _need(saved.authority.schema_version==_BUNDLE)
    return saved


def equivalence_loop_claimed_for_publication(registry,project_id):
    saved = native_loop_claimed_for_publication(registry,project_id)
    _need(saved.authority.schema_version==_FLAT)
    return saved
