"""Private typed commitments for the exact-predictor-tuple source.

Use the existing source-intake database, not a second identity namespace.
A receipt contains digests/counts only; raw membership and CSV never appear
in the registry. The trusted evaluator computes the two derivations from its
one reserved fetch, seals the snapshots, then commits these metadata.
"""
from dataclasses import asdict, dataclass
from uuid import uuid4

from harness import _llm_json
from harness.assessment_host import _digest, _hex
from harness.contracts.common import canonical_json, canonical_sha256
from harness.source_intake_reservation import ApprovedSource, SourceIntakeLedger
from .declarative_combined_partition import MIN_DEVELOPMENT_ROWS, MIN_HOLDOUT_ROWS
from .declarative_equivalence_partition import EquivalenceDerivation
from .declarative_equivalence_nested import EquivalenceNestedReceipt
from .declarative_limits import MAX_ROWS


@dataclass(frozen=True, repr=False)
class EquivalenceIntakeBinding:
    source: ApprovedSource
    descriptor_sha256: str   # equivalence extension; source contains the original publisher descriptor/normalizer
    outer_plan_sha256: str
    inner_plan_sha256: str
    outer_role_evidence_sha256: str
    inner_role_evidence_sha256: str
    schema_version: str = "equivalence-intake-binding.v1"

    def __post_init__(self):
        if type(self.source) is not ApprovedSource or self.schema_version != "equivalence-intake-binding.v1":
            raise ValueError("Exact reviewed source and original equivalence plan binding required.")
        self.source.__post_init__()
        for pin in (self.descriptor_sha256, self.outer_plan_sha256, self.inner_plan_sha256,
                    self.outer_role_evidence_sha256, self.inner_role_evidence_sha256):
            _digest(pin)
        if (self.outer_plan_sha256 == self.inner_plan_sha256
                or self.outer_role_evidence_sha256 == self.inner_role_evidence_sha256):
            raise ValueError("Two distinct equivalence plan and evidence identities required.")

    @classmethod
    def from_planning(cls, source, planning_binding):
        if (type(source) is not ApprovedSource or planning_binding.source_binding_sha256 != source.binding_sha256
                or planning_binding.descriptor.source_binding_sha256 != source.binding_sha256
                or planning_binding.descriptor.publisher_descriptor_sha256 != source.descriptor_sha256
                or planning_binding.outer_plan.descriptor_sha256 != planning_binding.descriptor.descriptor_sha256
                or planning_binding.inner_plan.outer_plan_sha256 != planning_binding.outer_plan.plan_sha256):
            raise ValueError("Both original plans must name this source and reviewed extension.")
        return cls(source, planning_binding.descriptor.descriptor_sha256,
                   planning_binding.outer_plan.plan_sha256, planning_binding.inner_plan.plan_sha256,
                   planning_binding.outer_role_evidence_sha256, planning_binding.inner_role_evidence_sha256)


@dataclass(frozen=True, repr=False)
class EquivalenceSourceReceipt:
    binding: EquivalenceIntakeBinding
    store_id: str
    attempt_id: str
    raw_sha256: str
    normalized_sha256: str
    custody_artifact_sha256: str
    outer: EquivalenceDerivation
    nested: EquivalenceNestedReceipt
    schema_version: str = "equivalence-source-receipt.v1"

    def __post_init__(self):
        b, o, n = self.binding, self.outer, self.nested
        if (self.schema_version != "equivalence-source-receipt.v1" or type(b) is not EquivalenceIntakeBinding
                or type(o) is not EquivalenceDerivation or o.schema_version != "equivalence-outer-derivation.v1"
                or o.scope != "unseen_full_predictor_tuples_only" or o.conflict_policy != "retain_all_rows"
                or type(n) is not EquivalenceNestedReceipt or n.schema_version != "equivalence-nested-receipt.v1"):
            raise ValueError("Exact equivalence source and nested receipt types required.")
        b.__post_init__()
        _hex(self.store_id, 32); _hex(self.attempt_id, 32)
        for value in (self.raw_sha256, self.normalized_sha256, self.custody_artifact_sha256):
            _digest(value)
        for row in (asdict(o), asdict(n)):
            for field, value in row.items():
                if field.endswith("_sha256"):
                    _digest(value)
                elif field.endswith(("_rows", "_units")) and (type(value) is not int or not 1 <= value <= MAX_ROWS):
                    raise ValueError("Invalid bounded equivalence population.")
        parts = {o.development_sha256, o.holdout_sha256, n.search_sha256, n.confirmation_sha256}
        if ((o.source_binding_sha256, o.descriptor_sha256, o.plan_sha256, o.role_evidence_sha256)
                != (b.source.binding_sha256, b.descriptor_sha256, b.outer_plan_sha256, b.outer_role_evidence_sha256)
                or (n.outer_derivation_sha256, n.outer_plan_sha256, n.inner_plan_sha256, n.inner_role_evidence_sha256)
                != (o.derivation_sha256, b.outer_plan_sha256, b.inner_plan_sha256, b.inner_role_evidence_sha256)
                or o.full_normalized_sha256 != self.normalized_sha256 or n.development_sha256 != o.development_sha256
                or o.full_rows != o.development_rows + o.holdout_rows or o.development_rows < MIN_DEVELOPMENT_ROWS
                or o.holdout_rows < MIN_HOLDOUT_ROWS or o.full_units != o.development_units + o.holdout_units
                or o.development_units > o.development_rows or o.holdout_units > o.holdout_rows
                or n.search_rows + n.confirmation_rows != o.development_rows or n.confirmation_rows < 5
                or n.search_rows < 25 or o.development_membership_sha256 == o.holdout_membership_sha256
                or n.search_membership_sha256 == n.confirmation_membership_sha256 or len(parts) != 4
                or parts & {self.raw_sha256, self.normalized_sha256}
                or self.custody_artifact_sha256 in self.content_digests):
            raise ValueError("Equivalence source/partition commitments differ from original admission.")

    source = property(lambda self: self.binding.source)
    development_sha256 = property(lambda self: self.outer.development_sha256)
    search_sha256 = property(lambda self: self.nested.search_sha256)
    holdout_sha256 = property(lambda self: self.outer.holdout_sha256)
    holdout_alias_digests = property(lambda self: tuple(sorted({self.raw_sha256, self.normalized_sha256})))
    receipt_sha256 = property(lambda self: canonical_sha256(asdict(self)))

    @property
    def content_digests(self):
        return frozenset((self.raw_sha256, self.normalized_sha256, self.outer.development_sha256,
                          self.outer.holdout_sha256, self.nested.search_sha256, self.nested.confirmation_sha256))


def equivalence_source_receipt_json(receipt):
    if type(receipt) is not EquivalenceSourceReceipt:
        raise ValueError("Expected exact typed equivalence source receipt.")
    return canonical_json(asdict(receipt))


def equivalence_source_receipt_from_json(raw):
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= 1024 * 1024:
            raise ValueError
        doc = _llm_json.loads(raw)
        b = doc["binding"]; s = b["source"]
        if type(s["aliases"]) is not list:
            raise ValueError
        s["aliases"] = tuple(s["aliases"])
        b["source"] = ApprovedSource(**s)
        doc["binding"] = EquivalenceIntakeBinding(**b)
        doc["outer"] = EquivalenceDerivation(**doc["outer"])
        doc["nested"] = EquivalenceNestedReceipt(**doc["nested"])
        value = EquivalenceSourceReceipt(**doc)
        if equivalence_source_receipt_json(value) != raw:
            raise ValueError
        return value
    except (KeyError, ValueError, TypeError, AttributeError, RecursionError, OverflowError, UnicodeError):
        raise ValueError("Invalid canonical equivalence source receipt.") from None


@dataclass(frozen=True, repr=False)
class EquivalenceIntakeState:
    status: str
    receipt: EquivalenceSourceReceipt | None = None


def _read(ledger, db, binding):
    if type(ledger) is not SourceIntakeLedger or type(binding) is not EquivalenceIntakeBinding:
        raise ValueError("Require original intake ledger and typed equivalence binding.")
    s = binding.source; keys = sorted(s._keys())
    families = {r[0] for r in db.execute(
        f"SELECT family FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys)}
    row = db.execute("SELECT binding,attempt,status,raw,normalized,artifact FROM intakes WHERE family=?",
                     (s.family,)).fetchone()
    if not families and row is None:
        return None
    if (row is None or families != {s.family} or
            {r[0] for r in db.execute("SELECT key FROM aliases WHERE family=?", (s.family,))} != set(keys)):
        raise ValueError("Equivalence source alias or locator conflicts with prior intake.")
    _hex(row[1], 32)
    receipt = None
    if row[2] == "committed":
        receipt = equivalence_source_receipt_from_json(row[0].encode())
        if ((receipt.binding, receipt.store_id, receipt.attempt_id, receipt.raw_sha256, receipt.normalized_sha256,
             receipt.custody_artifact_sha256) != (binding, ledger.store_id, row[1], *row[3:])):
            raise ValueError("Committed equivalence receipt does not match the pinned intake.")
    elif (row[2] not in ("reserved", "closed_without_receipt") or row[3:] != (None, None, None)
          or row[0] != canonical_json(asdict(binding)).decode()):
        raise ValueError("Equivalence intake does not match original mode, source and two documentary plans.")
    content = {r[0] for r in db.execute("SELECT digest FROM content WHERE family=?", (s.family,))}
    if content != (set() if receipt is None else receipt.content_digests):
        raise ValueError("Equivalence custody content index conflict.")
    return row[1], EquivalenceIntakeState(row[2], receipt)


def equivalence_state(ledger, binding):
    with ledger._transaction(False) as db:
        record = _read(ledger, db, binding)
    return EquivalenceIntakeState("unattempted") if record is None else record[1]


def equivalence_reserve(ledger, binding):
    attempt = uuid4().hex
    with ledger._transaction(True) as db:
        if _read(ledger, db, binding) is not None:
            raise ValueError("Equivalence source intake already spent.")
        s = binding.source
        db.execute("INSERT INTO intakes VALUES (?,?,?,'reserved',NULL,NULL,NULL)",
                   (s.family, canonical_json(asdict(binding)).decode(), attempt))
        db.executemany("INSERT INTO aliases VALUES (?,?)", ((k, s.family) for k in sorted(s._keys())))
    with ledger._transaction(False) as db:
        if _read(ledger, db, binding) != (attempt, EquivalenceIntakeState("reserved")):
            raise ValueError("Equivalence reservation readback failed.")
    return attempt


def equivalence_commit(ledger, binding, attempt, *, retrieved_locator, raw_sha256, normalized_sha256,
                       custody_artifact_sha256, outer, nested):
    if type(binding) is not EquivalenceIntakeBinding or retrieved_locator != binding.source.locator:
        raise ValueError("Retrieved locator differs from reviewed equivalence source.")
    receipt = EquivalenceSourceReceipt(binding, ledger.store_id, attempt, raw_sha256, normalized_sha256,
                                      custody_artifact_sha256, outer, nested)
    family = binding.source.family; keys = tuple(sorted(receipt.content_digests))
    duplicate = False
    with ledger._transaction(True) as db:
        record = _read(ledger, db, binding)
        if record is None or record[0] != attempt:
            raise ValueError("No matching equivalence reservation.")
        state = record[1]
        if state.status == "reserved":
            duplicate = db.execute(f"SELECT 1 FROM content WHERE digest IN ({','.join('?' for _ in keys)})", keys).fetchone() is not None
            if duplicate:
                db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (family,))
            else:
                db.executemany("INSERT INTO content VALUES (?,?)", ((k, family) for k in keys))
                db.execute("UPDATE intakes SET binding=?,status='committed',raw=?,normalized=?,artifact=? WHERE family=?",
                           (equivalence_source_receipt_json(receipt).decode(), raw_sha256, normalized_sha256,
                            custody_artifact_sha256, family))
        elif state != EquivalenceIntakeState("committed", receipt):
            raise ValueError("Terminal equivalence intake cannot change.")
    if duplicate:
        raise ValueError("Another source already committed this content; equivalence intake spent without receipt.")
    verify_equivalence_receipt(ledger, receipt)
    return receipt


def equivalence_close(ledger, binding, attempt):
    with ledger._transaction(True) as db:
        record = _read(ledger, db, binding)
        if record is None or record[0] != attempt:
            raise ValueError("No matching equivalence reservation.")
        if record[1].status == "reserved":
            db.execute("UPDATE intakes SET status='closed_without_receipt' WHERE family=?", (binding.source.family,))
        elif record[1].status != "closed_without_receipt":
            raise ValueError("Committed equivalence source cannot be reopened or changed.")
    return equivalence_state(ledger, binding)


def verify_equivalence_receipt(ledger, receipt):
    if (type(receipt) is not EquivalenceSourceReceipt or receipt.store_id != ledger.store_id or
            equivalence_state(ledger, receipt.binding) != EquivalenceIntakeState("committed", receipt)):
        raise ValueError("No matching committed equivalence source receipt.")
    return receipt.receipt_sha256
