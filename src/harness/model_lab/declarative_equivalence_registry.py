"""Single-use host launch for a committed equivalence source, metadata only.

Shares all registry and evaluation ledgers with the existing source kinds but
has a distinct canonical representation and a distinct (Search-only) claim.
Durable registry lookup verifies the source commitment; it does not restore
a planning session, replenish its budget, or grant evaluation permission.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import secrets
from urllib.parse import urlsplit
from uuid import uuid4

from harness import _llm_json
from harness.assessment_host import AssessmentHostRegistry, _digest, _hex
from harness.combined_assessment_authority import _settings, _reject_registry_source_overlap
from harness.contracts.common import canonical_json, canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger
from harness.source_intake_reservation import SourceIntakeLedger
from .declarative_equivalence_custody import (
    EquivalenceIntakeBinding, EquivalenceSourceReceipt, equivalence_source_receipt_from_json,
)

_SCHEMA = "prospective-equivalence-assessment-host.v1"


def _fixture_status(source):
    synthetic = tuple(v.startswith("synthetic:") for v in (source.family, source.edition, *source.aliases))
    invalid = (urlsplit(source.locator).hostname or "").endswith(".invalid")
    if invalid != all(synthetic) or invalid != any(synthetic):
        raise ValueError("Real and fixture equivalence source identities cannot be mixed.")
    return invalid


@dataclass(frozen=True, repr=False)
class EquivalenceHostAuthority:
    draft_id: str
    project_id: str
    receipt: EquivalenceSourceReceipt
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
    # The original clock stays with the relay. This is not a new time grant.
    admission_calls: int
    fixture_only: bool
    schema_version: str = _SCHEMA

    def __post_init__(self):
        for value in (self.draft_id, self.project_id, self.intake_store_id, self.confirmation_store_id, self.final_store_id):
            _hex(value, 32)
        for value in (self.planning_sha256, self.planning_binding_sha256, self.accepted_goal_sha256,
                      self.approved_scope_sha256):
            _digest(value)
        _settings(self.model, self.effort, self.original_max_calls, self.original_max_seconds, self.max_response_bytes)
        if (self.schema_version != _SCHEMA or type(self.receipt) is not EquivalenceSourceReceipt
                or self.receipt.store_id != self.intake_store_id or self.fixture_only is not _fixture_status(self.receipt.source)
                or type(self.admission_calls) is not int or self.admission_calls != 2 or self.original_max_calls < 7
                or len({self.intake_store_id, self.confirmation_store_id, self.final_store_id}) != 3):
            raise ValueError("Equivalence authority differs from typed source, planning or pinned stores.")
        self.receipt.__post_init__()
        # Validate the original (not restarted/subtracted) seven-turn budget
        # and exact approved model/scope even for a read-only publication.
        from harness.broker.dot_equivalence_transport import EquivalencePlanningScope
        reviewed = EquivalencePlanningScope(self.receipt.source.binding_sha256, self.receipt.binding.descriptor_sha256,
            self.accepted_goal_sha256, self.approved_scope_sha256, self.model, self.effort,
            self.original_max_calls, self.original_max_seconds, self.max_response_bytes)
        if reviewed.planning_sha256 != self.planning_sha256:
            raise ValueError("Original equivalence planning scope or budget changed.")

    authority_sha256 = property(lambda self: canonical_sha256(asdict(self)))
    search_sha256 = property(lambda self: self.receipt.search_sha256)
    holdout_sha256 = property(lambda self: self.receipt.holdout_sha256)
    holdout_alias_digests = property(lambda self: self.receipt.holdout_alias_digests)


@dataclass(frozen=True, repr=False)
class EquivalenceClaimedHost:
    handle: str
    claim_id: str
    authority: EquivalenceHostAuthority
    intake_ledger: SourceIntakeLedger
    confirmation_ledger: CustodyLedger
    custody: CustodyContext

    authority_sha256 = property(lambda self: self.authority.authority_sha256)

    def verify_source(self):
        return self.intake_ledger.verify_equivalence_receipt(self.authority.receipt)


@dataclass(frozen=True, repr=False)
class EquivalencePublicationIdentity:
    authority: EquivalenceHostAuthority
    claim_id: str


def equivalence_authority_json(authority):
    if type(authority) is not EquivalenceHostAuthority:
        raise ValueError("Require the exact equivalence host authority.")
    return canonical_json(asdict(authority))


def equivalence_authority_from_json(raw):
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= 1024 * 1024:
            raise ValueError
        doc = _llm_json.loads(raw)
        doc["receipt"] = equivalence_source_receipt_from_json(canonical_json(doc["receipt"]))
        value = EquivalenceHostAuthority(**doc)
        if equivalence_authority_json(value) != raw:
            raise ValueError
        return value
    except (KeyError, TypeError, ValueError, UnicodeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("Invalid canonical equivalence registry authority.") from None


def _stored_equivalence(row):
    a = equivalence_authority_from_json(row[4].encode())
    if (row[:4] != (a.draft_id, a.project_id, a.receipt.receipt_sha256, a.authority_sha256)
            or row[5] not in ("registered", "claimed") or (row[6] is not None) != (row[5] == "claimed")):
        raise ValueError("Equivalence registry identity/claim mismatch.")
    if row[6] is not None:
        _hex(row[6], 32)
    return a, row[5], row[6]


def _lookup(db, handle):
    row = db.execute("""SELECT draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id
                        FROM authorities WHERE handle=?""", (_digest(handle),)).fetchone()
    if row is None:
        raise ValueError("No matching equivalence launch.")
    return _stored_equivalence(row)


def _check_source(registry, a):
    if type(registry) is not AssessmentHostRegistry or type(a) is not EquivalenceHostAuthority:
        raise ValueError("Require original equivalence authority and pinned registry.")
    registry._verify_store_identities()
    if (a.intake_store_id, a.confirmation_store_id, a.final_store_id) != tuple(s.store_id for s in registry._ledgers()):
        raise ValueError("Equivalence registry store pin mismatch.")
    registry._intake.verify_equivalence_receipt(a.receipt)


def equivalence_known_source_keys(a):
    if type(a) is not EquivalenceHostAuthority:
        raise ValueError("Require typed equivalence host authority.")
    return a.receipt.source._keys() | {"content:" + digest for digest in a.receipt.content_digests}


@contextmanager
def _evaluation_fresh(registry, family, source_keys):
    keys = tuple(sorted(key for key in source_keys if key.startswith(("id:", "content:"))))
    with registry._confirmation._transaction(True) as c, registry._final._transaction(True) as f:
        for db in (c, f):
            if (db.execute("SELECT 1 FROM attempts WHERE family=?", (family,)).fetchone()
                    or db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})", keys).fetchone()):
                raise ValueError("Prior evaluation prevents fresh equivalence admission.")
        yield


def reserve_equivalence_source(registry, binding):
    """Evaluator pre-body gate. Check all known lineage in the shared namespace.

    At this point only the ORIGINAL family/aliases/locator are known; compare
    full and sliced content additionally at intake commit and host registration.
    Commit the source reservation before releasing the shared freshness locks.
    """
    from harness.combined_assessment_authority import _known_source_keys, _read_stored_authority
    if type(registry) is not AssessmentHostRegistry or type(binding) is not EquivalenceIntakeBinding:
        raise ValueError("Require pinned host registry and exact source binding.")
    registry._verify_store_identities()
    keys = binding.source._keys()
    with registry._transaction(True) as db:
        for row in db.execute("SELECT draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id FROM authorities"):
            if _known_source_keys(_read_stored_authority(row)) & keys:
                raise ValueError("Prior host admission prevents fresh equivalence intake.")
        with _evaluation_fresh(registry, binding.source.family, keys):
            return registry._intake.reserve_equivalence(binding)


@contextmanager
def equivalence_search_release_guard(registry, receipt):
    """Close the post-fetch/pre-claim interval before even emitting Search.

    Content not known at reservation may identify an older assessment's DEV
    or held population. Validate every data identity, and retain registry and
    both score-store locks through the narrow trusted Search frame handoff.
    This does not issue a claim or authorize research or a score.
    """
    from harness.combined_assessment_authority import _known_source_keys, _read_stored_authority
    if type(registry) is not AssessmentHostRegistry or type(receipt) is not EquivalenceSourceReceipt:
        raise ValueError("Require committed typed receipt before Search transfer.")
    with registry._transaction(True) as db:
        registry._verify_store_identities()
        registry._intake.verify_equivalence_receipt(receipt)
        keys = receipt.source._keys() | {"content:" + d for d in receipt.content_digests}
        for row in db.execute("SELECT draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id FROM authorities"):
            if _known_source_keys(_read_stored_authority(row)) & keys:
                raise ValueError("Prior host source content prevents equivalence Search transfer.")
        with _evaluation_fresh(registry, receipt.source.family, keys):
            yield receipt.receipt_sha256


def assert_equivalence_search_fresh(registry, receipt):
    """Status only; use the block guard during the actual Search transfer."""
    with equivalence_search_release_guard(registry, receipt) as pin:
        return pin


def register_equivalence(registry, *, draft_id, project_id, receipt, planning_session, expected_binding_sha256):
    """Register only two exact native planning turns, verified by their live issuer."""
    from harness.broker.dot_equivalence_transport import DotEquivalenceTransport
    if (type(registry) is not AssessmentHostRegistry or type(planning_session) is not DotEquivalenceTransport
            or type(receipt) is not EquivalenceSourceReceipt):
        raise ValueError("Require the pinned registry, native planning session, and typed committed source.")
    planning_session.check_live()
    proof = planning_session.require_verified_binding(_digest(expected_binding_sha256))
    s = planning_session.scope
    if (planning_session.calls_consumed != 2 or proof.binding_sha256 != expected_binding_sha256
            or proof.scope != s or s.source_binding_sha256 != receipt.source.binding_sha256
            or s.descriptor_sha256 != receipt.binding.descriptor_sha256 or proof.source_binding_sha256 != s.source_binding_sha256
            or receipt.binding != EquivalenceIntakeBinding.from_planning(planning_session.source, proof)):
        raise ValueError("Equivalence source is not bound to both original live plan choices.")
    a = EquivalenceHostAuthority(draft_id, project_id, receipt, *(x.store_id for x in registry._ledgers()),
        s.planning_sha256, expected_binding_sha256, s.accepted_goal_sha256, s.approved_scope_sha256,
        s.model, s.effort, s.max_calls, s.max_seconds, s.max_response_bytes, 2, _fixture_status(receipt.source))
    encoded = equivalence_authority_json(a); a = equivalence_authority_from_json(encoded)
    handle = secrets.token_hex(32)
    with registry._transaction(True) as db:
        _check_source(registry, a)
        with _evaluation_fresh(registry, a.receipt.source.family, equivalence_known_source_keys(a)):
            if db.execute("""SELECT 1 FROM authorities WHERE draft_id IN (?,?) OR project_id IN (?,?) OR source_receipt=?""",
                          (draft_id, project_id, draft_id, project_id, receipt.receipt_sha256)).fetchone():
                raise ValueError("Equivalence source, draft or project already has a host authority.")
            _reject_registry_source_overlap(db, a)
            planning_session.check_live()
            db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)", (
                handle, draft_id, project_id, receipt.receipt_sha256, a.authority_sha256, encoded.decode()))
            db.commit()
    with registry._transaction(False) as db:
        if _lookup(db, handle) != (a, "registered", None):
            raise ValueError("Equivalence registration readback failed.")
    return {"handle": handle, "status": "registered"}


def claim_equivalence(registry, handle, *, draft_id, project_id, search_sha256, approved_scope_sha256):
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require original pinned equivalence registry.")
    _hex(draft_id, 32); _hex(project_id, 32); _digest(search_sha256); _digest(approved_scope_sha256)
    claim_id = uuid4().hex
    with registry._transaction(True) as db:
        a, status, _ = _lookup(db, handle)
        if (status != "registered" or (draft_id, project_id, search_sha256, approved_scope_sha256)
                != (a.draft_id, a.project_id, a.search_sha256, a.approved_scope_sha256)):
            raise ValueError("Equivalence claim spent or differs from admitted Search and scope.")
        _check_source(registry, a)
        with _evaluation_fresh(registry, a.receipt.source.family, equivalence_known_source_keys(a)):
            _reject_registry_source_overlap(db, a, exclude_handle=handle)
            db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?", (claim_id, handle))
            db.commit()
    if verify_equivalence_claim(registry, handle, claim_id, a.authority_sha256) != a:
        raise ValueError("Equivalence claim readback failed.")
    src = a.receipt.source
    return EquivalenceClaimedHost(handle, claim_id, a, registry._intake, registry._confirmation,
        CustodyContext(registry._final, src.family, src.edition, src.aliases, a.holdout_alias_digests))


def verify_equivalence_claim(registry, handle, claim_id, authority_sha256):
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require pinned equivalence registry.")
    _hex(claim_id, 32); _digest(authority_sha256)
    with registry._transaction(False) as db:
        authority, status, actual = _lookup(db, handle)
    if status != "claimed" or actual != claim_id or authority.authority_sha256 != authority_sha256:
        raise ValueError("No matching consumed equivalence claim.")
    _check_source(registry, authority)
    return authority


def equivalence_claimed_for_publication(registry, project_id):
    if type(registry) is not AssessmentHostRegistry:
        raise ValueError("Require pinned equivalence registry.")
    _hex(project_id, 32)
    with registry._transaction(False) as db:
        row = db.execute("SELECT handle FROM authorities WHERE project_id=?", (project_id,)).fetchone()
        if row is None:
            raise ValueError("No matching claimed equivalence publication.")
        a, status, claim_id = _lookup(db, row[0])
    if status != "claimed" or a.project_id != project_id:
        raise ValueError("No matching claimed equivalence publication.")
    _check_source(registry, a)
    return EquivalencePublicationIdentity(a, claim_id)
