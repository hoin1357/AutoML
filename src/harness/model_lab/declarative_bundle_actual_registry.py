"""Reserve, register and consume a native multi-table launch on the shared stores.

Registry → Confirmation → Final ordering holds through reservation or claim
commit. During pre-body reservation only known identifiers are checked. Before
even transferring Search frames the committed identities of all observed
constituents/derivations must be fresh, including against older score stores.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import secrets
from uuid import uuid4

from harness import _llm_json
from harness.assessment_host import AssessmentHostRegistry, _digest, _hex
from harness.combined_assessment_authority import _known_source_keys, _read_stored_authority, _reject_registry_source_overlap, _settings
from harness.contracts.common import canonical_json, canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from .declarative_bundle_actual_custody import (BundleIntakeBinding, BundleSourceReceipt, _reserve_intake,
    verify_bundle_receipt, verify_bundle_planning_lineage, bundle_source_receipt_from_json)
from .declarative_equivalence_registry import _evaluation_fresh, _fixture_status


_SCHEMA = "prospective-native-bundle-assessment-host.v1"
_COLS = "draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id"


def _need(ok):
    if not ok: raise ValueError("Native bundle launch, source lineage, scope or registry pin invalid.")


@dataclass(frozen=True, repr=False)
class BundleHostAuthority:
    draft_id: str
    project_id: str
    receipt: BundleSourceReceipt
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
    schema_version: str = _SCHEMA

    def __post_init__(self):
        for v in (self.draft_id,self.project_id,self.intake_store_id,self.confirmation_store_id,self.final_store_id): _hex(v,32)
        for v in (self.planning_sha256,self.planning_binding_sha256,self.accepted_goal_sha256,self.approved_scope_sha256): _digest(v)
        _settings(self.model,self.effort,self.original_max_calls,self.original_max_seconds,self.max_response_bytes)
        _need(self.schema_version==_SCHEMA and type(self.receipt) is BundleSourceReceipt
              and self.receipt.store_id==self.intake_store_id and self.fixture_only is _fixture_status(self.receipt.source)
              and type(self.admission_calls) is int and self.admission_calls==3 and self.original_max_calls>=8
              and self.planning_binding_sha256==self.receipt.binding.planning_binding_sha256
              and len({self.intake_store_id,self.confirmation_store_id,self.final_store_id})==3)
        self.receipt.__post_init__()
        from harness.broker.dot_bundle_native_transport import BundleNativePlanningScope
        scope=BundleNativePlanningScope(self.receipt.source.binding_sha256,self.receipt.binding.metadata_sha256,
            self.accepted_goal_sha256,self.approved_scope_sha256,self.model,self.effort,
            self.original_max_calls,self.original_max_seconds,self.max_response_bytes)
        _need(scope.planning_sha256==self.planning_sha256)

    authority_sha256=property(lambda self:canonical_sha256(asdict(self)))
    search_sha256=property(lambda self:self.receipt.search_sha256)
    holdout_sha256=property(lambda self:self.receipt.holdout_sha256)
    holdout_alias_digests=property(lambda self:self.receipt.holdout_alias_digests)


@dataclass(frozen=True, repr=False)
class BundleClaimedHost:
    handle: str
    claim_id: str
    authority: BundleHostAuthority
    intake_ledger: SourceIntakeLedger
    confirmation_ledger: CustodyLedger
    custody: CustodyContext

    authority_sha256=property(lambda self:self.authority.authority_sha256)

    def verify_source(self):
        return verify_bundle_receipt(self.intake_ledger,self.authority.receipt)


@dataclass(frozen=True, repr=False)
class BundlePublicationIdentity:
    authority: BundleHostAuthority
    claim_id: str


def bundle_authority_json(a):
    _need(type(a) is BundleHostAuthority)
    return canonical_json(asdict(a))


def bundle_authority_from_json(raw):
    try:
        _need(type(raw) is bytes and 0<len(raw)<=1024**2)
        d=_llm_json.loads(raw); d["receipt"]=bundle_source_receipt_from_json(canonical_json(d["receipt"]))
        a=BundleHostAuthority(**d); _need(bundle_authority_json(a)==raw); return a
    except (KeyError,TypeError,ValueError,UnicodeError,AttributeError,RecursionError,OverflowError):
        raise ValueError("Invalid canonical native bundle registry authority.") from None


def _stored_bundle(row):
    a=bundle_authority_from_json(row[4].encode())
    _need(row[:4]==(a.draft_id,a.project_id,a.receipt.receipt_sha256,a.authority_sha256)
          and row[5] in {"registered","claimed"} and (row[6] is not None)==(row[5]=="claimed"))
    if row[6] is not None: _hex(row[6],32)
    return a,row[5],row[6]


def _lookup(db,handle):
    row=db.execute(f"SELECT {_COLS} FROM authorities WHERE handle=?",(_digest(handle),)).fetchone()
    _need(row is not None)
    return _stored_bundle(row)


def _check_source(registry,a):
    _need(type(registry) is AssessmentHostRegistry and type(a) is BundleHostAuthority)
    registry._verify_store_identities()
    _need((a.intake_store_id,a.confirmation_store_id,a.final_store_id)==tuple(l.store_id for l in registry._ledgers()))
    verify_bundle_receipt(registry._intake,a.receipt)


def bundle_known_source_keys(a):
    _need(type(a) is BundleHostAuthority)
    return a.receipt.binding._keys()|{"content:"+d for d in a.receipt.content_digests}


def _registry_fresh(db,keys):
    for row in db.execute(f"SELECT {_COLS} FROM authorities"):
        if keys.intersection(_known_source_keys(_read_stored_authority(row))):
            raise ValueError("Prior registry lineage prevents native bundle admission or Search release.")


def reserve_bundle_source(registry,binding):
    _need(type(registry) is AssessmentHostRegistry and type(binding) is BundleIntakeBinding)
    registry._verify_store_identities(); binding.__post_init__()
    keys=binding._keys()|{"content:"+d for d in binding.promised}
    with registry._transaction(True) as db:
        _registry_fresh(db,keys)
        with _evaluation_fresh(registry,binding.source.family,keys):
            return _reserve_intake(registry._intake,binding)


@contextmanager
def bundle_search_release_guard(registry,receipt):
    _need(type(registry) is AssessmentHostRegistry and type(receipt) is BundleSourceReceipt)
    with registry._transaction(True) as db:
        registry._verify_store_identities()
        verify_bundle_receipt(registry._intake,receipt)
        keys=receipt.binding._keys()|{"content:"+d for d in receipt.content_digests}
        _registry_fresh(db,keys)
        with _evaluation_fresh(registry,receipt.source.family,keys):
            yield receipt.receipt_sha256


def assert_bundle_search_fresh(registry,receipt):
    """Status only. Keep the real frame writes inside the release guard."""
    with bundle_search_release_guard(registry,receipt) as pin: return pin


def register_bundle(registry,*,draft_id,project_id,receipt,planning_session,expected_binding_sha256):
    from harness.broker.dot_bundle_native_transport import DotBundleNativeTransport
    _need(type(registry) is AssessmentHostRegistry and type(receipt) is BundleSourceReceipt
        and type(planning_session) is DotBundleNativeTransport)
    planning_session.check_live()
    proof=planning_session.require_verified_binding(_digest(expected_binding_sha256))
    s=planning_session.scope
    _need(planning_session.calls_consumed==3 and planning_session.remaining_calls>=5 and proof.scope==s
          and proof.binding_sha256==expected_binding_sha256 and s.source_binding_sha256==receipt.source.binding_sha256
          and s.descriptor_sha256==receipt.binding.metadata_sha256)
    verify_bundle_planning_lineage(receipt,planning_session.source,proof)
    a=BundleHostAuthority(draft_id,project_id,receipt,*(l.store_id for l in registry._ledgers()),
        s.planning_sha256,expected_binding_sha256,s.accepted_goal_sha256,s.approved_scope_sha256,
        s.model,s.effort,s.max_calls,s.max_seconds,s.max_response_bytes,3,_fixture_status(receipt.source))
    encoded=bundle_authority_json(a); a=bundle_authority_from_json(encoded); handle=secrets.token_hex(32)
    with registry._transaction(True) as db:
        _check_source(registry,a)
        with _evaluation_fresh(registry,receipt.source.family,bundle_known_source_keys(a)):
            if db.execute("""SELECT 1 FROM authorities WHERE draft_id IN (?,?) OR project_id IN (?,?) OR source_receipt=?""",
                          (draft_id,project_id,draft_id,project_id,receipt.receipt_sha256)).fetchone():
                raise ValueError("Native bundle source, draft or project admission already spent.")
            _reject_registry_source_overlap(db,a)
            planning_session.check_live()
            db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)",
                (handle,draft_id,project_id,receipt.receipt_sha256,a.authority_sha256,encoded.decode()))
            db.commit()
    with registry._transaction(False) as db: _need(_lookup(db,handle)==(a,"registered",None))
    return {"handle":handle,"status":"registered"}


def claim_bundle(registry,handle,*,draft_id,project_id,search_sha256,approved_scope_sha256):
    _need(type(registry) is AssessmentHostRegistry)
    _hex(draft_id,32); _hex(project_id,32); _digest(search_sha256); _digest(approved_scope_sha256)
    claim_id=uuid4().hex
    with registry._transaction(True) as db:
        a,status,_=_lookup(db,handle)
        _need(status=="registered" and (draft_id,project_id,search_sha256,approved_scope_sha256)==
              (a.draft_id,a.project_id,a.search_sha256,a.approved_scope_sha256))
        _check_source(registry,a)
        with _evaluation_fresh(registry,a.receipt.source.family,bundle_known_source_keys(a)):
            _reject_registry_source_overlap(db,a,exclude_handle=handle)
            db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?",(claim_id,handle))
            db.commit()
    _need(verify_bundle_claim(registry,handle,claim_id,a.authority_sha256)==a)
    src=a.receipt.source
    return BundleClaimedHost(handle,claim_id,a,registry._intake,registry._confirmation,
          CustodyContext(registry._final,src.family,src.edition,src.aliases,a.holdout_alias_digests))


def verify_bundle_claim(registry,handle,claim_id,authority_sha256):
    _need(type(registry) is AssessmentHostRegistry); _hex(claim_id,32); _digest(authority_sha256)
    with registry._transaction(False) as db: a,status,actual=_lookup(db,handle)
    _need((status,actual,a.authority_sha256)==("claimed",claim_id,authority_sha256))
    _check_source(registry,a)
    return a


def bundle_claimed_for_publication(registry,project_id):
    _need(type(registry) is AssessmentHostRegistry); _hex(project_id,32)
    with registry._transaction(False) as db:
        row=db.execute("SELECT handle FROM authorities WHERE project_id=?",(project_id,)).fetchone()
        _need(row is not None)
        a,status,claim_id=_lookup(db,row[0])
    _need(status=="claimed" and a.project_id==project_id); _check_source(registry,a)
    return BundlePublicationIdentity(a,claim_id)
