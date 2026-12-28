"""Typed source custody for one original, multiply-related publisher edition.

Only metadata lives here. The evaluator observes bytes in stages, and records
every newly seen content identity before continuing to the next stage. An
ambiguous outcome cannot authorize another retrieval. No stand-alone joined
CSV identity, secondary database, scoring token, or research-role payload.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
from uuid import uuid4

from harness import _llm_json
from harness.assessment_host import _digest, _hex
from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger, _locator
from .declarative_bundle_custody import BundleMemberIdentity, bundle_normalization_sha256
from .declarative_bundle_join import BundleReceipt, MemberReceipt, StepReceipt, _doc_sha
from .declarative_bundle_plan import bind_bundle_members, prepare_bundle_join
from .declarative_bundle_zip import validate_bundle_zip_names
from .declarative_combined_partition import MIN_DEVELOPMENT_ROWS, MIN_HOLDOUT_ROWS
from .declarative_equivalence_partition import EquivalenceDerivation
from .declarative_equivalence_nested import EquivalenceNestedReceipt
from .declarative_limits import MAX_ROWS, MAX_DATA_BYTES


def _need(ok):
    if not ok:
        raise ValueError("Invalid native bundle source, lineage or partition binding.")


@dataclass(frozen=True, repr=False)
class BundleConstituent:
    name: str
    aliases: tuple[str, ...]
    publisher_sha256: str | None


@dataclass(frozen=True, repr=False)
class BundleIntakeBinding:
    source: ApprovedSource
    constituents: tuple[BundleConstituent, ...]  # fact then approved execution order, not directory order
    ignored_members: tuple[str, ...]
    source_edition_sha256: str
    metadata_sha256: str
    planning_binding_sha256: str
    prebody_sha256: str
    publisher_descriptor_sha256: str  # output dictionary
    descriptor_sha256: str  # exact-tuple documentary extension
    join_plan_sha256: str
    outer_plan_sha256: str
    inner_plan_sha256: str
    join_role_evidence_sha256: str
    outer_role_evidence_sha256: str
    inner_role_evidence_sha256: str
    schema_version: str = "native-bundle-intake-binding.v1"

    def __post_init__(self):
        _need(self.schema_version == "native-bundle-intake-binding.v1" and type(self.source) is ApprovedSource
              and type(self.constituents) is tuple and 2 <= len(self.constituents) <= 3
              and all(type(m) is BundleConstituent for m in self.constituents))
        self.source.__post_init__()
        for k, v in vars(self).items():
            if k.endswith("_sha256"):
                _digest(v)
        _need(len({self.join_role_evidence_sha256,self.outer_role_evidence_sha256,self.inner_role_evidence_sha256}) == 3
            and len({self.join_plan_sha256,self.outer_plan_sha256,self.inner_plan_sha256}) == 3
            and self.source.normalization_sha256 == bundle_normalization_sha256(ignored_members=self.ignored_members))
        validate_bundle_zip_names(fact_member=self.constituents[0].name,
            lookup_members=tuple(m.name for m in self.constituents[1:]),ignored_members=self.ignored_members)
        seen = set(); pins = set()
        for m in self.constituents:
            _need(type(m.aliases) is tuple and 1 <= len(m.aliases) <= len(self.source.aliases)
                  and m.aliases == tuple(sorted(set(m.aliases)))
                  and set(m.aliases) <= set(self.source.aliases) and not seen.intersection(m.aliases))
            seen.update(m.aliases)
            if m.publisher_sha256 is not None:
                _digest(m.publisher_sha256); _need(m.publisher_sha256 not in pins); pins.add(m.publisher_sha256)

    @property
    def promised(self):
        return frozenset(m.publisher_sha256 for m in self.constituents if m.publisher_sha256 is not None)

    def _keys(self):
        # ApprovedSource includes the literal family + all aliases and hashed
        # exact source locator. Additionally account for a standalone member
        # locator when it was explicitly included as a constituent alias.
        keys = self.source._keys() | {"id:"+self.source.locator, "bundle-edition:"+self.source_edition_sha256}
        for alias in self.source.aliases:
            if alias.startswith("https://"):
                keys.add("locator:"+sha256(_locator(alias).encode()).hexdigest())
        return keys

    @classmethod
    def from_planning(cls, source, proof, *, member_aliases, ignored_members=()):
        from harness.broker.dot_bundle_native_transport import BundleNativeBinding
        from harness.broker.dot_native_loop_transport import BundleLoopBinding
        _need(type(source) is ApprovedSource and type(proof) in (BundleNativeBinding,BundleLoopBinding) and type(member_aliases) is dict)
        d, p = proof.bundle_descriptor, proof.join_plan
        lock = prepare_bundle_join(d,p)
        members = (d.fact,*(next(m for m in d.lookups if m.member == j.lookup_member) for j in p.joins))
        _need(source.descriptor_sha256 == d.descriptor_sha256
              and proof.source_binding_sha256 == source.binding_sha256
              and lock.prebody_sha256 == proof.prebody_sha256
              and proof.publisher_descriptor.descriptor_sha256 == lock.derived_descriptor_sha256
              and proof.descriptor.publisher_descriptor_sha256 == lock.derived_descriptor_sha256
              and proof.descriptor.source_binding_sha256 == source.binding_sha256
              and proof.outer_plan.descriptor_sha256 == proof.descriptor.descriptor_sha256
              and proof.inner_plan.outer_plan_sha256 == proof.outer_plan.plan_sha256
              and set(member_aliases) == {m.member for m in members}
              and all(type(v) is tuple for v in member_aliases.values()))
        return cls(source,tuple(BundleConstituent(m.member,tuple(sorted(member_aliases[m.member])),m.publisher_sha256)
            for m in members),ignored_members,d.source_edition_sha256,proof.metadata.descriptor_sha256,
            proof.binding_sha256,lock.prebody_sha256,lock.derived_descriptor_sha256,proof.descriptor.descriptor_sha256,
            p.plan_sha256,proof.outer_plan.plan_sha256,proof.inner_plan.plan_sha256,
            proof.join_role_evidence_sha256,proof.outer_role_evidence_sha256,proof.inner_role_evidence_sha256)


@dataclass(frozen=True, repr=False)
class BundleSourceReceipt:
    binding: BundleIntakeBinding
    store_id: str
    attempt_id: str
    raw_sha256: str  # archive, not the joined CSV
    normalized_sha256: str  # joined output, not an independently admitted source
    custody_artifact_sha256: str
    outer: EquivalenceDerivation
    nested: EquivalenceNestedReceipt
    members: tuple[BundleMemberIdentity, ...]
    join: BundleReceipt
    population_lf_sha256: tuple[str, ...]  # joined, DEV, Search, Confirmation, Final; record terminators only
    prediction_contract_sha256: str
    schema_version: str = "native-bundle-source-receipt.v1"

    def __post_init__(self):
        b,j,o,n = self.binding,self.join,self.outer,self.nested
        _need(self.schema_version=="native-bundle-source-receipt.v1" and type(b) is BundleIntakeBinding
              and type(self.members) is tuple and type(j) is BundleReceipt and j.schema_version=="bundle-join-receipt.v1"
              and type(o) is EquivalenceDerivation and o.schema_version=="equivalence-outer-derivation.v1"
              and o.scope=="unseen_full_predictor_tuples_only" and o.conflict_policy=="retain_all_rows"
              and type(n) is EquivalenceNestedReceipt and n.schema_version=="equivalence-nested-receipt.v1")
        b.__post_init__(); _hex(self.store_id,32); _hex(self.attempt_id,32)
        for pin in (self.raw_sha256,self.normalized_sha256,self.custody_artifact_sha256,self.prediction_contract_sha256):
            _digest(pin)
        _need(type(self.population_lf_sha256) is tuple and len(self.population_lf_sha256)==5)
        for d in self.population_lf_sha256: _digest(d)
        for doc in (asdict(j),asdict(o),asdict(n)):
            for k,v in doc.items():
                if k.endswith("_sha256"): _digest(v)
                if k.endswith(("_rows","_units")): _need(type(v) is int and 1<=v<=MAX_ROWS)
        _need(j.join_sha256==_doc_sha({"schema_version":"bundle-join-binding.v1","admission_sha256":j.admission_sha256,
                                        "plan_sha256":j.plan_sha256}))
        _need(type(j.members) is tuple and type(j.steps) is tuple
              and len(self.members)==len(j.members)==len(b.constituents)==len(j.steps)+1)
        for m,k,decl in zip(self.members,j.members,b.constituents,strict=True):
            _need(type(m) is BundleMemberIdentity and type(k) is MemberReceipt and m.member==k.member==decl.name
                  and type(k.byte_count) is int and 0<k.byte_count<=MAX_DATA_BYTES
                  and type(k.rows) is int and 0<k.rows<=MAX_ROWS and type(m.normalized_bytes) is int
                  and 0<m.normalized_bytes<=MAX_DATA_BYTES and _digest(m.raw_sha256)==k.sha256
                  and decl.publisher_sha256 in (None,m.raw_sha256))
            _digest(m.normalized_sha256); _digest(m.normalized_lf_sha256)
        for step, member in zip(j.steps,j.members[1:],strict=True):
            _need(type(step) is StepReceipt and step.member==member.member and type(step.matched) is int
                  and type(step.unmatched) is int and min(step.matched,step.unmatched)>=0 and
                  step.matched+step.unmatched==j.fact_rows)
        # All four immutable labelled populations must be distinct from each
        # other, from the full edition, and from both standalone table bodies.
        part = {o.development_sha256,o.holdout_sha256,n.search_sha256,n.confirmation_sha256}
        _need((o.source_binding_sha256,o.descriptor_sha256,o.plan_sha256,o.role_evidence_sha256)==
              (b.source.binding_sha256,b.descriptor_sha256,b.outer_plan_sha256,b.outer_role_evidence_sha256)
              and (n.outer_derivation_sha256,n.outer_plan_sha256,n.inner_plan_sha256,n.inner_role_evidence_sha256)==
              (o.derivation_sha256,b.outer_plan_sha256,b.inner_plan_sha256,b.inner_role_evidence_sha256)
              and o.full_normalized_sha256==self.normalized_sha256==j.output_sha256
              and self.raw_sha256!=self.normalized_sha256 and n.development_sha256==o.development_sha256
              and j.members[0].rows==j.fact_rows==o.full_rows==o.development_rows+o.holdout_rows
              and o.development_rows>=MIN_DEVELOPMENT_ROWS and o.holdout_rows>=MIN_HOLDOUT_ROWS
              and o.full_units==o.development_units+o.holdout_units
              and o.development_units<=o.development_rows and o.holdout_units<=o.holdout_rows
              and n.search_rows+n.confirmation_rows==o.development_rows and n.search_rows>=25 and n.confirmation_rows>=5
              and o.development_membership_sha256!=o.holdout_membership_sha256
              and n.search_membership_sha256!=n.confirmation_membership_sha256 and len(part)==4
              and not part.intersection(self.member_digests|{self.raw_sha256,self.normalized_sha256})
              and len(set(self.population_lf_sha256))==5 and
              not set(self.population_lf_sha256).intersection(part|self.member_digests|{self.raw_sha256,self.normalized_sha256})
              and len({m.normalized_sha256 for m in self.members})==len(self.members)
              and self.custody_artifact_sha256 not in self.content_digests)

    source = property(lambda self:self.binding.source)
    development_sha256 = property(lambda self:self.outer.development_sha256)
    search_sha256 = property(lambda self:self.nested.search_sha256)
    holdout_sha256 = property(lambda self:self.outer.holdout_sha256)
    receipt_sha256 = property(lambda self:canonical_sha256(asdict(self)))

    @property
    def member_digests(self):
        return frozenset(d for m in self.members for d in (m.raw_sha256,m.normalized_sha256,m.normalized_lf_sha256))

    @property
    def content_digests(self):
        return self.member_digests | set(self.population_lf_sha256) | {self.raw_sha256,self.normalized_sha256,self.development_sha256,
                                      self.search_sha256,self.nested.confirmation_sha256,self.holdout_sha256}
    @property
    def holdout_alias_digests(self):
        # Every known body identity is a reuse barrier, not a new dataset.
        return tuple(sorted(self.content_digests-{self.holdout_sha256}))


def verify_bundle_planning_lineage(receipt, source, proof):
    """Recompute the mechanical join and prediction contract from the live approved plan and actually observed pins."""
    from .declarative_bundle_actual_materialize import prediction_contract_for
    b=receipt.binding
    _need(BundleIntakeBinding.from_planning(source,proof,member_aliases={m.name:m.aliases for m in b.constituents},
          ignored_members=b.ignored_members)==b)
    admission,plan,join_pin=bind_bundle_members(proof.bundle_descriptor,proof.join_plan,
        {m.member:m.raw_sha256 for m in receipt.members},expected_prebody_sha256=b.prebody_sha256)
    _need((join_pin,_doc_sha(admission),_doc_sha(plan))==
          (receipt.join.join_sha256,receipt.join.admission_sha256,receipt.join.plan_sha256))
    _need(prediction_contract_for(proof,expected_binding_sha256=b.planning_binding_sha256,
          members=receipt.members,archive_sha256=receipt.raw_sha256).contract_sha256==receipt.prediction_contract_sha256)


def bundle_source_receipt_json(receipt):
    _need(type(receipt) is BundleSourceReceipt)
    return canonical_json(asdict(receipt))


def bundle_source_receipt_from_json(raw):
    try:
        _need(type(raw) is bytes and 0<len(raw)<=1024**2)
        d=_llm_json.loads(raw); b=d["binding"]; s=b["source"]
        s["aliases"]=tuple(s["aliases"]); b["source"]=ApprovedSource(**s)
        b["constituents"]=tuple(BundleConstituent(**(m|{"aliases":tuple(m["aliases"])})) for m in b["constituents"])
        b["ignored_members"]=tuple(b["ignored_members"]); d["binding"]=BundleIntakeBinding(**b)
        d["members"]=tuple(BundleMemberIdentity(**m) for m in d["members"])
        d["population_lf_sha256"]=tuple(d["population_lf_sha256"])
        j=d["join"]; j["members"]=tuple(MemberReceipt(**m) for m in j["members"]); j["steps"]=tuple(StepReceipt(**s) for s in j["steps"])
        d["join"]=BundleReceipt(**j); d["outer"]=EquivalenceDerivation(**d["outer"]); d["nested"]=EquivalenceNestedReceipt(**d["nested"])
        r=BundleSourceReceipt(**d); _need(bundle_source_receipt_json(r)==raw); return r
    except (KeyError,ValueError,TypeError,AttributeError,RecursionError,OverflowError,UnicodeError):
        raise ValueError("Invalid canonical native bundle receipt.") from None


@dataclass(frozen=True, repr=False)
class BundleIntakeState:
    status: str
    receipt: BundleSourceReceipt | None = None


def _read(ledger,db,b):
    _need(type(ledger) is SourceIntakeLedger and type(b) is BundleIntakeBinding)
    b.__post_init__()
    keys=sorted(b._keys()); family=b.source.family
    families={r[0] for r in db.execute(f"SELECT family FROM aliases WHERE key IN ({','.join('?' for _ in keys)})",keys)}
    row=db.execute("SELECT binding,attempt,status,raw,normalized,artifact FROM intakes WHERE family=?",(family,)).fetchone()
    if row is None and not families: return None
    _need(row is not None and families=={family} and {r[0] for r in db.execute("SELECT key FROM aliases WHERE family=?",(family,))}==set(keys))
    known={_digest(r[0]) for r in db.execute("SELECT digest FROM content WHERE family=?",(family,))}
    _hex(row[1],32); _need(b.promised <= known)
    receipt=None
    if row[2]=="committed":
        receipt=bundle_source_receipt_from_json(row[0].encode())
        _need((receipt.binding,receipt.store_id,receipt.attempt_id,receipt.raw_sha256,receipt.normalized_sha256,receipt.custody_artifact_sha256)==(b,ledger.store_id,row[1],*row[3:]) and receipt.content_digests==known)
    else:
        _need(row[2] in {"reserved","closed_without_receipt"} and row[3:]==(None,None,None)
              and row[0]==canonical_json(asdict(b)).decode() and len(known)<=32)
    return row[1],BundleIntakeState(row[2],receipt),known


def bundle_state(ledger,binding):
    with ledger._transaction(False) as db: state=_read(ledger,db,binding)
    return BundleIntakeState("unattempted") if state is None else state[1]


def _reserve_intake(ledger,b):
    """Called under registry and C/F freshness locks, never a public body gateway."""
    attempt=uuid4().hex; family=b.source.family
    with ledger._transaction(True) as db:
        if _read(ledger,db,b) is not None:
            raise ValueError("Original native bundle admission already spent.")
        if b.promised:
            _need(db.execute(f"SELECT 1 FROM content WHERE digest IN ({','.join('?' for _ in b.promised)})",sorted(b.promised)).fetchone() is None)
        db.execute("INSERT INTO intakes VALUES (?,?,?,'reserved',NULL,NULL,NULL)",(family,canonical_json(asdict(b)).decode(),attempt))
        db.executemany("INSERT INTO aliases VALUES (?,?)",((k,family) for k in sorted(b._keys())))
        db.executemany("INSERT INTO content VALUES (?,?)",((d,family) for d in sorted(b.promised)))
    with ledger._transaction(False) as db: _need(_read(ledger,db,b)==(attempt,BundleIntakeState("reserved"),b.promised))
    return attempt


def observe_bundle_content(ledger,binding,attempt,digests):
    """Keep non-overlapping newly observed bodies even if their sibling collides."""
    _need(type(digests) in (set,frozenset) and 0<len(digests)<=32)
    for d in digests: _digest(d)
    family=binding.source.family
    with ledger._transaction(True) as db:
        state=_read(ledger,db,binding); _need(state is not None and state[:2]==(attempt,BundleIntakeState("reserved")))
        _,_,known=state; _need(len(known|digests)<=32)
        fresh=sorted(digests-known)
        if not fresh: return
        used={r[0] for r in db.execute(f"SELECT digest FROM content WHERE digest IN ({','.join('?' for _ in fresh)})",fresh)}
        db.executemany("INSERT INTO content VALUES (?,?)",((k,family) for k in fresh if k not in used))
        if used:
            db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?",(family,))
    if used: raise ValueError("Previously admitted member or partition; native bundle admission spent.")


def commit_bundle(ledger,binding,attempt,*,retrieved_locator,raw_sha256,normalized_sha256,custody_artifact_sha256,
                  outer,nested,members,join,population_lf_sha256,prediction_contract_sha256):
    _need(type(binding) is BundleIntakeBinding and retrieved_locator==binding.source.locator)
    r=BundleSourceReceipt(binding,ledger.store_id,attempt,raw_sha256,normalized_sha256,custody_artifact_sha256,
                          outer,nested,members,join,population_lf_sha256,prediction_contract_sha256)
    with ledger._transaction(True) as db:
        state=_read(ledger,db,binding); _need(state is not None and state[0]==attempt and state[2]==r.content_digests)
        if state[1].status=="reserved":
            db.execute("UPDATE intakes SET binding=?,status='committed',raw=?,normalized=?,artifact=? WHERE family=?",
                        (bundle_source_receipt_json(r).decode(),raw_sha256,normalized_sha256,custody_artifact_sha256,binding.source.family))
        else: _need(state[1]==BundleIntakeState("committed",r))
    verify_bundle_receipt(ledger,r); return r


def close_bundle(ledger,binding,attempt):
    with ledger._transaction(True) as db:
        state=_read(ledger,db,binding); _need(state is not None and state[0]==attempt and state[1].status!="committed")
        if state[1].status=="reserved": db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?",(binding.source.family,))
    return bundle_state(ledger,binding)


def verify_bundle_receipt(ledger,receipt):
    _need(type(receipt) is BundleSourceReceipt and receipt.store_id==ledger.store_id and
          bundle_state(ledger,receipt.binding)==BundleIntakeState("committed",receipt))
    return receipt.receipt_sha256
