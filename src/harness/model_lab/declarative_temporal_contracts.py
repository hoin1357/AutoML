"""Distinct temporal v3 host and evaluation commitments.

Stage 2 exposes a synthetic-only host seam on the same pinned registry and
custody stores. It does not open source bodies, train, score, grant an
evaluator reservation, or change a v1/v2 authority/manifest/receipt format.
The actual temporal worker/evaluator must separately verify its admission,
partition, artifact, role evidence and one-use evaluation reservation.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import re
import secrets
import sqlite3
from uuid import uuid4

from harness import _llm_json
from harness._artifact_io import sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.combined_assessment_authority import _settings, _known_source_keys, _read_stored_authority
from harness.contracts.common import canonical_json, canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation, LedgerState
from harness.source_intake_reservation import SourceIntakeLedger
from .declarative_limits import MAX_ROWS
from .declarative_temporal_plan import (
    TemporalFinalSplitPlan, TemporalPublisherDescriptor, validate_temporal_plan_against_descriptor,
    verify_temporal_admission_evidence,
)
from .declarative_temporal_receipt import (
    TemporalDevReceipt, TemporalFinalSourceBinding, bind_temporal_final_source,
    temporal_dev_receipt_from_json, temporal_final_source_binding_from_json, temporal_known_source_keys,
)

_PLANNING = "temporal-planning-authority.v3"
_LOCK = "temporal-private-scope-lock.v3"
_AUTHORITY = "prospective-temporal-assessment-host.v3"
_TRAINING = "temporal-frozen-training-binding.v3"
_MANIFEST = "temporal-judge-manifest.v3"
_FINAL = "temporal-final-binding.v3"
_C_RECEIPT = "temporal-confirmation-receipt.v3"
_F_RECEIPT = "temporal-final-receipt.v3"
_MAX_META = 4 * 1024 * 1024
_CANDIDATE_ID = re.compile(r"temporal-candidate-[a-f0-9]{24}")
_BASELINE_ID = re.compile(r"temporal-baseline-[a-f0-9]{24}")


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}",value):
        raise ValueError("Expected an exact temporal SHA-256 commitment.")
    return value


def _id(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{32}",value):
        raise ValueError("Invalid exact temporal host/store identity.")
    return value


def _candidate_pair(candidate,baseline):
    if (type(candidate) is not str or not _CANDIDATE_ID.fullmatch(candidate)
            or (baseline is not None and (type(baseline) is not str or not _BASELINE_ID.fullmatch(baseline)
                                         or baseline==candidate))):
        raise ValueError("Require exact distinct selected temporal experiment IDs.")


def _schema(value,expected):
    if type(value) is not str or value!=expected:
        raise ValueError("Unexpected temporal contract version.")


def _record(value,expected_type):
    if type(value) is not expected_type:
        raise ValueError("Require an exact typed temporal record.")
    encoded=canonical_json(asdict(value))
    if not 0<len(encoded)<=_MAX_META:
        raise ValueError("Temporal private record exceeds its bounded size.")
    return encoded


def _parse(raw,schema,decode,expected_type):
    try:
        if type(raw) is not bytes or not 0<len(raw)<=_MAX_META:
            raise ValueError
        doc=_llm_json.loads(raw)
        if type(doc) is not dict or doc.get("schema_version")!=schema:
            raise ValueError
        value=decode(doc)
        if _record(value,expected_type)!=raw:
            raise ValueError
        return value
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,UnicodeError,RecursionError):
        raise ValueError("Invalid or noncanonical typed temporal record.") from None


@dataclass(frozen=True,repr=False)
class TemporalPlanningAuthority:
    development_source_binding_sha256: str
    final_source_binding_sha256: str
    descriptor_sha256: str
    accepted_goal_sha256: str
    approved_scope_sha256: str
    model: str
    effort: str
    max_calls: int
    max_seconds: int | float
    max_response_bytes: int
    schema_version: str = _PLANNING

    def __post_init__(self):
        _schema(self.schema_version,_PLANNING)
        for value in (self.development_source_binding_sha256,self.final_source_binding_sha256,
                      self.descriptor_sha256,self.accepted_goal_sha256,self.approved_scope_sha256):
            _digest(value)
        if self.development_source_binding_sha256==self.final_source_binding_sha256:
            raise ValueError("Temporal planning requires distinct approved original sources.")
        _settings(self.model,self.effort,self.max_calls,self.max_seconds,self.max_response_bytes)

    @property
    def planning_authority_sha256(self):
        return canonical_sha256(asdict(self))


@dataclass(frozen=True,repr=False)
class TemporalScopeLock:
    plan_json: str
    descriptor_json: str
    schema_version: str = _LOCK

    def __post_init__(self):
        _schema(self.schema_version,_LOCK)
        if (type(self.plan_json) is not str or type(self.descriptor_json) is not str
                or not 0<len(self.plan_json.encode())+len(self.descriptor_json.encode())<=2*1024*1024):
            raise ValueError("Invalid bounded private temporal scope lock.")
        plan,descriptor=self.plan,self.descriptor
        if (canonical_json(plan.model_dump(mode="json")).decode()!=self.plan_json
                or canonical_json(descriptor.model_dump(mode="json")).decode()!=self.descriptor_json):
            raise ValueError("Require exact canonical temporal lock metadata.")
        validate_temporal_plan_against_descriptor(plan,descriptor)

    @property
    def plan(self):
        return TemporalFinalSplitPlan.model_validate(_llm_json.loads(self.plan_json))

    @property
    def descriptor(self):
        return TemporalPublisherDescriptor.model_validate(_llm_json.loads(self.descriptor_json))

    @classmethod
    def from_plan_descriptor(cls,*,plan,descriptor):
        if type(plan) is not TemporalFinalSplitPlan or type(descriptor) is not TemporalPublisherDescriptor:
            raise ValueError("Require exact typed temporal scope.")
        return cls(canonical_json(plan.model_dump(mode="json")).decode(),
                   canonical_json(descriptor.model_dump(mode="json")).decode())


@dataclass(frozen=True,repr=False)
class TemporalHostAuthority:
    draft_id: str
    project_id: str
    development_sha256: str
    approved_scope_sha256: str
    dev_receipt: TemporalDevReceipt
    final_binding: TemporalFinalSourceBinding
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    planning: TemporalPlanningAuthority
    scope_lock: TemporalScopeLock
    admission_calls: int
    admission_elapsed_seconds: int | float
    final_capable: bool = True
    fixture_only: bool = True
    schema_version: str = _AUTHORITY

    def __post_init__(self):
        _schema(self.schema_version,_AUTHORITY)
        for value in (self.draft_id,self.project_id,self.intake_store_id,self.confirmation_store_id,self.final_store_id):
            _id(value)
        _digest(self.development_sha256)
        _digest(self.approved_scope_sha256)
        if (type(self.planning) is not TemporalPlanningAuthority or type(self.scope_lock) is not TemporalScopeLock
                or type(self.dev_receipt) is not TemporalDevReceipt or type(self.final_binding) is not TemporalFinalSourceBinding
                or self.fixture_only is not True or type(self.final_capable) is not bool
                or len({self.intake_store_id,self.confirmation_store_id,self.final_store_id})!=3):
            raise ValueError("Require the inactive synthetic temporal host contract and distinct stores.")
        d,f,p=self.dev_receipt,self.final_binding,self.planning
        plan,descriptor=self.scope_lock.plan,self.scope_lock.descriptor
        if (self.development_sha256!=d.development_sha256 or f.dev_receipt_sha256!=d.receipt_sha256
                or f.development_sha256!=d.development_sha256 or f.final_receipt.store_id!=self.intake_store_id
                or (d.plan_sha256,d.descriptor_sha256,d.role_evidence_sha256)!=(f.plan_sha256,f.descriptor_sha256,f.role_evidence_sha256)
                or plan.plan_sha256!=d.plan_sha256 or descriptor.descriptor_sha256!=d.descriptor_sha256
                or p.descriptor_sha256!=d.descriptor_sha256 or p.approved_scope_sha256!=self.approved_scope_sha256
                or p.development_source_binding_sha256!=f.development_source.binding_sha256
                or p.final_source_binding_sha256!=f.final_receipt.source.binding_sha256):
            raise ValueError("Temporal host differs from independently planned source, scope or DEV membership.")
        rebuilt=bind_temporal_final_source(d,plan,expected_dev_receipt_sha256=d.receipt_sha256,
            expected_plan_sha256=d.plan_sha256,development_source=f.development_source,
            development_raw_sha256=f.development_raw_sha256,final_receipt=f.final_receipt,
            holdout_alias_digests=f.holdout_alias_digests)
        if rebuilt!=f or not all(value.startswith("synthetic:") for source in
                (f.development_source,f.final_receipt.source) for value in (source.family,source.edition,*source.aliases)):
            raise ValueError("Stage-2 temporal authority is synthetic fixture only.")
        if (type(self.admission_calls) is not int or not 1<=self.admission_calls<=3
                or type(self.admission_elapsed_seconds) not in (int,float)
                or not 0<=self.admission_elapsed_seconds<p.max_seconds
                or not math.isfinite(self.admission_elapsed_seconds)
                or not 0<self.max_calls<=24 or not 0<self.max_seconds<=1800):
            raise ValueError("Temporal admission has no bounded remaining original research budget.")

    @property
    def plan_sha256(self):return self.dev_receipt.plan_sha256
    @property
    def descriptor_sha256(self):return self.dev_receipt.descriptor_sha256
    @property
    def role_evidence_sha256(self):return self.dev_receipt.role_evidence_sha256
    @property
    def receipt(self):return self.final_binding.final_receipt
    @property
    def holdout_sha256(self):return self.final_binding.holdout_sha256
    @property
    def holdout_alias_digests(self):return self.final_binding.holdout_alias_digests
    @property
    def upload_sha256(self):return self.development_sha256
    @property
    def model(self):return self.planning.model
    @property
    def effort(self):return self.planning.effort
    @property
    def max_calls(self):return self.planning.max_calls-self.admission_calls
    @property
    def max_seconds(self):return self.planning.max_seconds-self.admission_elapsed_seconds
    @property
    def max_response_bytes(self):return self.planning.max_response_bytes
    @property
    def authority_sha256(self):return canonical_sha256(asdict(self))


def temporal_authority_json(authority):
    return _record(authority,TemporalHostAuthority)


def temporal_authority_from_json(raw):
    def decode(doc):
        doc["planning"]=TemporalPlanningAuthority(**doc["planning"])
        doc["scope_lock"]=TemporalScopeLock(**doc["scope_lock"])
        doc["dev_receipt"]=temporal_dev_receipt_from_json(canonical_json(doc["dev_receipt"]))
        doc["final_binding"]=temporal_final_source_binding_from_json(canonical_json(doc["final_binding"]))
        return TemporalHostAuthority(**doc)
    return _parse(raw,_AUTHORITY,decode,TemporalHostAuthority)


def _verify_admission(authority,*,expected_authority_sha256,expected_planning_authority_sha256,
                      descriptor,accepted_goal,previous_validation_error,request_json,response_json,
                      diagnostic_json,observed_admission_calls,observed_admission_elapsed_seconds):
    if (type(authority) is not TemporalHostAuthority or authority.authority_sha256!=_digest(expected_authority_sha256)
            or authority.planning.planning_authority_sha256!=_digest(expected_planning_authority_sha256)
            or temporal_authority_from_json(temporal_authority_json(authority))!=authority
            or type(observed_admission_calls) is not int or observed_admission_calls!=authority.admission_calls
            or type(observed_admission_elapsed_seconds) not in (int,float)
            or observed_admission_elapsed_seconds!=authority.admission_elapsed_seconds
            or type(response_json) is not bytes
            or not 0<len(response_json)<=6*authority.max_response_bytes+4096):
        raise ValueError("Temporal host authority differs from its exact original planning and budget pins.")
    evidence=verify_temporal_admission_evidence(descriptor=descriptor,accepted_goal=accepted_goal,
        attempt_ordinal=authority.admission_calls,previous_validation_error=previous_validation_error,
        request_json=request_json,response_json=response_json,diagnostic_json=diagnostic_json,
        expected_planning_authority_sha256=authority.planning.planning_authority_sha256,
        expected_model=authority.model,expected_effort=authority.effort)
    receipt,proposal=evidence.receipt,evidence.proposal
    reviewed=TemporalPublisherDescriptor.model_validate(descriptor.model_dump(mode="json")
        if type(descriptor) is TemporalPublisherDescriptor else descriptor)
    if (evidence.role_evidence_sha256!=authority.role_evidence_sha256
            or canonical_sha256(receipt)!=authority.role_evidence_sha256
            or proposal.action!="propose" or proposal.plan is None
            or proposal.plan.plan_sha256!=authority.plan_sha256
            or receipt["descriptor_sha256"]!=authority.descriptor_sha256
            or receipt["accepted_goal_sha256"]!=authority.planning.accepted_goal_sha256
            or TemporalScopeLock.from_plan_descriptor(plan=proposal.plan,descriptor=reviewed)!=authority.scope_lock
            or len(_llm_json.loads(response_json)["raw_response"].encode())>authority.max_response_bytes):
        raise ValueError("Temporal role evidence differs from its exact admitted plan or original scope.")
    return authority.authority_sha256


@dataclass(frozen=True,repr=False)
class TemporalClaimedHost:
    handle: str
    claim_id: str
    authority: TemporalHostAuthority
    intake_ledger: SourceIntakeLedger
    confirmation_ledger: CustodyLedger
    custody: CustodyContext

    @property
    def authority_sha256(self):return self.authority.authority_sha256

    def verify_source(self):
        if type(self.authority) is not TemporalHostAuthority or self.intake_ledger.store_id!=self.authority.intake_store_id:
            raise ValueError("Temporal source differs from pinned intake store.")
        return self.intake_ledger.verify_receipt(self.authority.receipt)

    def research_settings(self):
        a=self.authority
        return {"model":a.model,"reasoning_effort":a.effort,"max_calls":a.max_calls,
            "max_seconds":a.max_seconds,"max_response_bytes":a.max_response_bytes,
            "assessment_authority_sha256":a.authority_sha256}


@dataclass(frozen=True,repr=False)
class TemporalPublicationIdentity:
    authority: TemporalHostAuthority
    claim_id: str


def _stored_temporal(row):
    authority=temporal_authority_from_json(row[4].encode())
    if (row[:4]!=(authority.draft_id,authority.project_id,authority.receipt.receipt_sha256,authority.authority_sha256)
            or row[5] not in ("registered","claimed") or (row[6] is not None)!=(row[5]=="claimed")):
        raise ValueError("Stored prospective temporal authority differs from exact commitment.")
    if row[6] is not None:_id(row[6])
    return authority,row[5],row[6]


def _temporal_lookup(db,handle):
    row=db.execute("""SELECT draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id
                      FROM authorities WHERE handle=?""",(_digest(handle),)).fetchone()
    if row is None:
        raise ValueError("No matching temporal launch handle.")
    return _stored_temporal(row)


def _check_source(registry,authority):
    if type(registry) is not AssessmentHostRegistry or type(authority) is not TemporalHostAuthority:
        raise ValueError("Require the existing pinned temporal host registry.")
    registry._verify_store_identities()
    if (authority.intake_store_id,authority.confirmation_store_id,authority.final_store_id)!=tuple(
            item.store_id for item in registry._ledgers()):
        raise ValueError("Temporal authority differs from pinned evaluator stores.")
    if registry._intake.verify_receipt(authority.receipt)!=authority.receipt.receipt_sha256:
        raise ValueError("Temporal final source intake receipt is unverified.")


def _reject_overlap(db,authority,*,exclude_handle=None):
    keys=temporal_known_source_keys(authority.final_binding,dev_receipt=authority.dev_receipt)
    for row in db.execute("""SELECT handle,draft_id,project_id,source_receipt,authority_sha,authority,status,claim_id
                            FROM authorities"""):
        if row[0]==exclude_handle:continue
        prior_doc=_llm_json.loads(row[5])
        if prior_doc.get("schema_version")==_AUTHORITY:
            prior,_,_=_stored_temporal(row[1:])
            other=temporal_known_source_keys(prior.final_binding,dev_receipt=prior.dev_receipt)
        else:
            # Read old canonical authority metadata with its own schema.
            other=_known_source_keys(_read_stored_authority(row[1:]))
        if keys & other:
            raise ValueError("Existing host authority already binds a known temporal source identity.")


@contextmanager
def _fresh_locks(registry,authority):
    # Registry BEGIN IMMEDIATE is already held. Source intake is immutable
    # committed metadata. Obtain Confirmation then Final writer locks, only
    # read aliases, and commit registry mutation before releasing both.
    _check_source(registry,authority)
    keys=tuple(sorted(key for key in temporal_known_source_keys(authority.final_binding,
        dev_receipt=authority.dev_receipt) if key.startswith(("id:","content:"))))
    with registry._confirmation._transaction(True) as confirmation:
        with registry._final._transaction(True) as final:
            for db in (confirmation,final):
                if (db.execute("SELECT 1 FROM attempts WHERE family IN (?,?)",
                        (authority.final_binding.development_source.family,authority.receipt.source.family)).fetchone()
                        or db.execute(f"SELECT 1 FROM aliases WHERE key IN ({','.join('?' for _ in keys)})",keys).fetchone()):
                    raise ValueError("Existing evaluation identity prevents fresh temporal authority.")
            yield


def _public(handle,status,authority):
    return {"handle":handle,"status":status,"capabilities":{
        "execution_kind":"trusted_declarative_temporal_assessment","research_only":True,
        "fixture_only":True,"official_evaluation_authorized":False,"final_capable":authority.final_capable,
        "model":authority.model,"effort":authority.effort,"max_calls":authority.max_calls,
        "max_seconds":authority.max_seconds,"max_response_bytes":authority.max_response_bytes}}


def register_temporal(registry,authority,**verified_admission):
    """Synthetic fixture registration only; no active real path."""
    if type(registry) is not AssessmentHostRegistry:raise ValueError("Require pinned host registry.")
    _verify_admission(authority,**verified_admission)
    encoded=temporal_authority_json(authority)
    authority=temporal_authority_from_json(encoded)
    if authority.authority_sha256!=verified_admission["expected_authority_sha256"]:
        raise ValueError("Temporal authority changed after evidence verification.")
    handle=secrets.token_hex(32)
    with registry._transaction(True) as db:
        with _fresh_locks(registry,authority):
            if db.execute("""SELECT 1 FROM authorities WHERE draft_id IN (?,?) OR project_id IN (?,?)
                            OR source_receipt=?""",(authority.draft_id,authority.project_id,authority.draft_id,
                                authority.project_id,authority.receipt.receipt_sha256)).fetchone():
                raise ValueError("Temporal project or source already has prospective authority.")
            _reject_overlap(db,authority)
            try:
                db.execute("INSERT INTO authorities VALUES (?,?,?,?,?,?,'registered',NULL)",(handle,
                    authority.draft_id,authority.project_id,authority.receipt.receipt_sha256,
                    authority.authority_sha256,encoded.decode()))
            except sqlite3.IntegrityError:
                raise ValueError("Temporal launch identity already spent.") from None
            db.commit()
    with registry._transaction(False) as db:
        if _temporal_lookup(db,handle)!=(authority,"registered",None):
            raise ValueError("Could not verify committed temporal registration.")
    return _public(handle,"registered",authority)


def claim_temporal(registry,handle,*,draft_id,project_id,development_sha256,approved_scope_sha256):
    """Trusted fixture metadata claim, never send full DEV to browser/worker."""
    if type(registry) is not AssessmentHostRegistry:raise ValueError("Require pinned temporal registry.")
    _id(draft_id);_id(project_id);_digest(development_sha256);_digest(approved_scope_sha256)
    claim_id=uuid4().hex
    with registry._transaction(True) as db:
        authority,status,_=_temporal_lookup(db,handle)
        if status!="registered":raise ValueError("Temporal launch handle is already spent.")
        if (draft_id,project_id,development_sha256,approved_scope_sha256)!=(authority.draft_id,authority.project_id,
                authority.development_sha256,authority.approved_scope_sha256):
            raise ValueError("Temporal launch is not its exact registered DEV and approved scope.")
        with _fresh_locks(registry,authority):
            _reject_overlap(db,authority,exclude_handle=handle)
            db.execute("UPDATE authorities SET status='claimed',claim_id=? WHERE handle=?",(claim_id,handle))
            db.commit()
    if verify_temporal_claim(registry,handle,claim_id,authority.authority_sha256)!=authority:
        raise ValueError("Could not verify consumed temporal launch.")
    source=authority.receipt.source
    custody=CustodyContext(registry._final,source.family,source.edition,source.aliases,authority.holdout_alias_digests)
    return TemporalClaimedHost(handle,claim_id,authority,registry._intake,registry._confirmation,custody)


def verify_temporal_claim(registry,handle,claim_id,authority_sha256):
    _id(claim_id);_digest(authority_sha256)
    if type(registry) is not AssessmentHostRegistry:raise ValueError("Require pinned temporal registry.")
    with registry._transaction(False) as db:
        authority,status,actual=_temporal_lookup(db,handle)
    if status!="claimed" or actual!=claim_id or authority.authority_sha256!=authority_sha256:
        raise ValueError("No matching consumed temporal authority.")
    _check_source(registry,authority)
    return authority


def temporal_claimed_for_publication(registry,project_id):
    _id(project_id)
    if type(registry) is not AssessmentHostRegistry:raise ValueError("Require pinned temporal registry.")
    with registry._transaction(False) as db:
        row=db.execute("SELECT handle FROM authorities WHERE project_id=?",(project_id,)).fetchone()
        if row is None:raise ValueError("No claimed temporal publication.")
        authority,status,claim_id=_temporal_lookup(db,row[0])
    if status!="claimed" or authority.project_id!=project_id:raise ValueError("No claimed temporal publication.")
    _check_source(registry,authority)
    return TemporalPublicationIdentity(authority,claim_id)


def temporal_public_status(registry,handle):
    if type(registry) is not AssessmentHostRegistry:raise ValueError("Require pinned temporal registry.")
    with registry._transaction(False) as db:
        authority,status,_=_temporal_lookup(db,handle)
    return _public(handle,status,authority)


@dataclass(frozen=True,repr=False)
class TemporalFrozenTrainingBinding:
    source_sha256: str
    training_sha256: str
    training_membership_sha256: str
    training_rows: int
    plan_sha256: str
    descriptor_sha256: str
    role_evidence_sha256: str
    dev_receipt_sha256: str
    authority_sha256: str
    method_sha256: str
    search_evidence_sha256: str
    engine_sha256: str
    experiment_sha256: str
    measurement_sha256: str
    freeze_choice_sha256: str
    candidate_id: str
    baseline_id: str | None
    artifact_kind: str
    schema_version: str = _TRAINING

    def __post_init__(self):
        _schema(self.schema_version,_TRAINING)
        for value in (self.source_sha256,self.training_sha256,self.training_membership_sha256,
                      self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256,
                      self.dev_receipt_sha256,self.authority_sha256,self.method_sha256,
                      self.search_evidence_sha256,self.engine_sha256,self.experiment_sha256,
                      self.measurement_sha256,self.freeze_choice_sha256):
            _digest(value)
        _candidate_pair(self.candidate_id,self.baseline_id)
        if (type(self.training_rows) is not int or not 0<self.training_rows<=MAX_ROWS
                or self.source_sha256==self.training_sha256
                or self.artifact_kind not in ("candidate","baseline")
                or (self.artifact_kind=="baseline" and self.baseline_id is None)):
            raise ValueError("Require exact selected temporal Search-only frozen artifact binding.")
        kind="model" if self.artifact_kind=="candidate" else "baseline"
        selected_id=("temporal-candidate-" if kind=="model" else "temporal-baseline-")+canonical_sha256({
            "measurement_kind":kind,"plan_sha256":self.plan_sha256,"method_sha256":self.method_sha256,
            "dev_receipt_sha256":self.dev_receipt_sha256,"experiment_sha256":self.experiment_sha256})[:24]
        if selected_id!=(self.candidate_id if kind=="model" else self.baseline_id):
            raise ValueError("Temporal selected experiment ID differs from exact measured experiment identity.")

    @property
    def binding_sha256(self):return canonical_sha256(asdict(self))

    @property
    def decision_sha256(self):return self.freeze_choice_sha256


def temporal_training_binding_json(binding):return _record(binding,TemporalFrozenTrainingBinding)
def temporal_training_binding_from_json(raw):
    return _parse(raw,_TRAINING,lambda doc:TemporalFrozenTrainingBinding(**doc),TemporalFrozenTrainingBinding)


def verify_temporal_training_binding(binding,*,dev_receipt,plan,expected_authority_sha256,
    expected_method_sha256,expected_search_evidence_sha256,expected_experiment_sha256,
    expected_measurement_sha256,expected_freeze_choice_sha256,expected_engine_sha256,
    candidate_id,baseline_id,artifact_kind):
    if (type(binding) is not TemporalFrozenTrainingBinding or type(dev_receipt) is not TemporalDevReceipt
            or type(plan) is not TemporalFinalSplitPlan
            or plan.plan_sha256!=dev_receipt.plan_sha256
            or (binding.source_sha256,binding.training_sha256,binding.training_membership_sha256,binding.training_rows)
                !=(dev_receipt.development_sha256,dev_receipt.frozen_search.csv_sha256,
                   dev_receipt.frozen_search.membership_sha256,dev_receipt.frozen_search.rows)
            or (binding.plan_sha256,binding.descriptor_sha256,binding.role_evidence_sha256,binding.dev_receipt_sha256)
                !=(dev_receipt.plan_sha256,dev_receipt.descriptor_sha256,dev_receipt.role_evidence_sha256,dev_receipt.receipt_sha256)
            or (binding.authority_sha256,binding.method_sha256,binding.search_evidence_sha256,binding.experiment_sha256,
                binding.measurement_sha256,binding.freeze_choice_sha256,binding.engine_sha256)
                !=tuple(_digest(value) for value in (expected_authority_sha256,expected_method_sha256,
                    expected_search_evidence_sha256,expected_experiment_sha256,expected_measurement_sha256,
                    expected_freeze_choice_sha256,expected_engine_sha256))
            or (binding.candidate_id,binding.baseline_id,binding.artifact_kind)!=(candidate_id,baseline_id,artifact_kind)):
        raise ValueError("Temporal training binding differs from exact registered Search membership or selected evidence.")
    return binding.binding_sha256


@dataclass(frozen=True,repr=False)
class TemporalJudgeManifest:
    authority_sha256: str
    final_source_binding_sha256: str
    dev_receipt_sha256: str
    plan_sha256: str
    method_sha256: str
    model_binding: TemporalFrozenTrainingBinding
    model_sha256: str
    baseline_binding: TemporalFrozenTrainingBinding | None
    baseline_sha256: str | None
    baseline_rule_id: str | None
    confirmation_sha256: str
    confirmation_rows: int
    holdout_sha256: str
    holdout_alias_digests: tuple[str,...]
    family: str
    edition: str
    aliases: tuple[str,...]
    intake_store_id: str
    confirmation_store_id: str
    final_store_id: str
    fixture_only: bool = True
    schema_version: str = _MANIFEST

    def __post_init__(self):
        _schema(self.schema_version,_MANIFEST)
        for value in (self.authority_sha256,self.final_source_binding_sha256,self.dev_receipt_sha256,
                      self.plan_sha256,self.method_sha256,self.model_sha256,self.confirmation_sha256,self.holdout_sha256):
            _digest(value)
        for value in (self.intake_store_id,self.confirmation_store_id,self.final_store_id):_id(value)
        if (self.fixture_only is not True or type(self.model_binding) is not TemporalFrozenTrainingBinding
                or self.model_binding.artifact_kind!="candidate"
                or (self.model_binding.authority_sha256,self.model_binding.dev_receipt_sha256,
                    self.model_binding.plan_sha256,self.model_binding.method_sha256)
                    !=(self.authority_sha256,self.dev_receipt_sha256,self.plan_sha256,self.method_sha256)
                or len({self.intake_store_id,self.confirmation_store_id,self.final_store_id})!=3
                or type(self.confirmation_rows) is not int or not 0<self.confirmation_rows<=MAX_ROWS
                or type(self.aliases) is not tuple or type(self.holdout_alias_digests) is not tuple
                or not all(type(item) is str and item.startswith("synthetic:") for item in
                           (self.family,self.edition,*self.aliases))
                or any((item is None)!=(self.model_binding.baseline_id is None) for item in
                       (self.baseline_binding,self.baseline_sha256,self.baseline_rule_id))):
            raise ValueError("Invalid exact fixture-only temporal judge manifest.")
        frozen=self.frozen("holdout","0"*64)
        object.__setattr__(self,"aliases",frozen.aliases)
        object.__setattr__(self,"holdout_alias_digests",frozen.holdout_alias_digests)
        identities=(self.model_binding.source_sha256,self.model_binding.training_sha256,
                    self.confirmation_sha256,self.holdout_sha256,*self.holdout_alias_digests)
        if len(set(identities))!=len(identities):
            raise ValueError("Temporal training, C and final source identities must be distinct.")
        if self.baseline_binding is not None:
            if (type(self.baseline_binding) is not TemporalFrozenTrainingBinding
                    or self.baseline_binding.artifact_kind!="baseline"
                    or self.baseline_rule_id not in ("constant_mean","constant_median")
                    or self.baseline_binding.experiment_sha256!=canonical_sha256({"rule_id":self.baseline_rule_id})
                    or self.baseline_binding.measurement_sha256==self.model_binding.measurement_sha256
                    or self.baseline_sha256==self.model_sha256):
                raise ValueError("Temporal comparator differs from selected measured baseline.")
            _digest(self.baseline_sha256)
            omit={"experiment_sha256","measurement_sha256","artifact_kind"}
            if ({k:v for k,v in asdict(self.baseline_binding).items() if k not in omit}
                    !={k:v for k,v in asdict(self.model_binding).items() if k not in omit}):
                raise ValueError("Temporal candidate and comparator must use the same selected Search-only freeze.")

    @property
    def candidate_id(self):return self.model_binding.candidate_id
    @property
    def baseline_id(self):return self.model_binding.baseline_id
    @property
    def search_evidence_sha256(self):return self.model_binding.search_evidence_sha256

    def digest(self):return canonical_sha256(asdict(self))

    def frozen(self,phase,commitment_sha256):
        if phase not in ("confirmation","holdout"):raise ValueError("Invalid temporal reservation phase.")
        _digest(commitment_sha256)
        contract=canonical_sha256({"schema_version":"temporal-evaluation-contract.v3",
            "plan_sha256":self.plan_sha256,"method_sha256":self.method_sha256,
            "dev_receipt_sha256":self.dev_receipt_sha256,"final_source_binding_sha256":self.final_source_binding_sha256})
        confirmation=phase=="confirmation"
        return FrozenEvaluation(self.family,self.edition,self.aliases,
            self.confirmation_sha256 if confirmation else self.holdout_sha256,
            commitment_sha256,contract,self.model_binding.experiment_sha256,self.model_sha256,
            () if confirmation else self.holdout_alias_digests)


def temporal_manifest_json(manifest):
    return _record(manifest,TemporalJudgeManifest)


def temporal_manifest_from_json(raw):
    def decode(doc):
        doc["model_binding"]=TemporalFrozenTrainingBinding(**doc["model_binding"])
        if doc["baseline_binding"] is not None:
            doc["baseline_binding"]=TemporalFrozenTrainingBinding(**doc["baseline_binding"])
        for name in ("holdout_alias_digests","aliases"):
            if type(doc[name]) is not list:raise ValueError
            doc[name]=tuple(doc[name])
        return TemporalJudgeManifest(**doc)
    return _parse(raw,_MANIFEST,decode,TemporalJudgeManifest)


def verify_temporal_manifest(manifest,*,authority,method,expected_manifest_sha256,model_bytes,baseline_bytes=None):
    """Verify immutable typed host/source/plan/method and model commitments.

    The evaluator must independently validate the inert artifact syntax and
    real freeze role/measurement evidence. This is not a reservation grant.
    """
    from .declarative_temporal_method import TemporalResearchMethod,validate_temporal_method
    from .declarative_temporal_numeric import temporal_engine_digest
    from .declarative_frozen import MAX_ARTIFACT_BYTES
    if (type(manifest) is not TemporalJudgeManifest or type(authority) is not TemporalHostAuthority
            or type(method) is not TemporalResearchMethod or authority.final_capable is not True
            or manifest.digest()!=_digest(expected_manifest_sha256)
            or temporal_manifest_from_json(temporal_manifest_json(manifest))!=manifest
            or type(model_bytes) is not bytes or not 0<len(model_bytes)<=MAX_ARTIFACT_BYTES
            or sha256(model_bytes)!=manifest.model_sha256):
        raise ValueError("Temporal manifest differs from the exact host or frozen artifact.")
    method=validate_temporal_method(method)
    receipt,source=authority.dev_receipt,authority.receipt.source
    if ((manifest.authority_sha256,manifest.final_source_binding_sha256,manifest.dev_receipt_sha256,
         manifest.plan_sha256,manifest.method_sha256)!=(authority.authority_sha256,authority.final_binding.binding_sha256,
             receipt.receipt_sha256,authority.plan_sha256,method.method_sha256)
            or (manifest.confirmation_sha256,manifest.confirmation_rows)!=(receipt.confirmation.csv_sha256,receipt.confirmation.rows)
            or (manifest.holdout_sha256,manifest.holdout_alias_digests)!=(authority.holdout_sha256,authority.holdout_alias_digests)
            or (manifest.family,manifest.edition,manifest.aliases)!=(source.family,source.edition,source.aliases)
            or (manifest.intake_store_id,manifest.confirmation_store_id,manifest.final_store_id)
                !=(authority.intake_store_id,authority.confirmation_store_id,authority.final_store_id)
            or manifest.baseline_rule_id!=method.comparison_rule_id):
        raise ValueError("Temporal manifest source, method or registered population differs from host authority.")
    engine=temporal_engine_digest()
    pairs=[(manifest.model_binding,model_bytes)]
    if manifest.baseline_binding is not None:
        if type(baseline_bytes) is not bytes or not 0<len(baseline_bytes)<=64*1024 or sha256(baseline_bytes)!=manifest.baseline_sha256:
            raise ValueError("Temporal baseline artifact digest differs.")
        pairs.append((manifest.baseline_binding,baseline_bytes))
    elif baseline_bytes is not None:
        raise ValueError("Unexpected unregistered temporal comparator artifact.")
    for binding,_ in pairs:
        verify_temporal_training_binding(binding,dev_receipt=receipt,plan=authority.scope_lock.plan,
            expected_authority_sha256=authority.authority_sha256,expected_method_sha256=method.method_sha256,
            expected_search_evidence_sha256=manifest.search_evidence_sha256,
            expected_experiment_sha256=binding.experiment_sha256,expected_measurement_sha256=binding.measurement_sha256,
            expected_freeze_choice_sha256=manifest.model_binding.freeze_choice_sha256,expected_engine_sha256=engine,
            candidate_id=manifest.candidate_id,baseline_id=manifest.baseline_id,artifact_kind=binding.artifact_kind)
    return manifest.digest()


@dataclass(frozen=True,repr=False)
class TemporalFinalBinding:
    manifest_sha256: str
    authority_sha256: str
    final_source_binding_sha256: str
    dev_receipt_sha256: str
    plan_sha256: str
    method_sha256: str
    confirmation_receipt_sha256: str
    prefinal_request_sha256: str
    prefinal_choice_sha256: str
    prefinal_relay_evidence_sha256: str
    candidate_id: str
    baseline_id: str | None
    requested_model: str
    requested_effort: str
    schema_version: str = _FINAL

    def __post_init__(self):
        _schema(self.schema_version,_FINAL)
        for value in (self.manifest_sha256,self.authority_sha256,self.final_source_binding_sha256,
                      self.dev_receipt_sha256,self.plan_sha256,self.method_sha256,
                      self.confirmation_receipt_sha256,self.prefinal_request_sha256,self.prefinal_choice_sha256,
                      self.prefinal_relay_evidence_sha256):_digest(value)
        _candidate_pair(self.candidate_id,self.baseline_id)
        _settings(self.requested_model,self.requested_effort,1,60,1024)

    def digest(self):return canonical_sha256(asdict(self))

    def frozen(self,manifest):
        if (type(manifest) is not TemporalJudgeManifest
                or (self.manifest_sha256,self.authority_sha256,self.final_source_binding_sha256,
                    self.dev_receipt_sha256,self.plan_sha256,self.method_sha256,self.candidate_id,self.baseline_id)
                !=(manifest.digest(),manifest.authority_sha256,manifest.final_source_binding_sha256,
                   manifest.dev_receipt_sha256,manifest.plan_sha256,manifest.method_sha256,
                   manifest.candidate_id,manifest.baseline_id)):
            raise ValueError("Temporal final choice differs from exact frozen manifest.")
        return manifest.frozen("holdout",self.digest())


def temporal_final_binding_json(binding):
    return _record(binding,TemporalFinalBinding)


def temporal_final_binding_from_json(raw):
    return _parse(raw,_FINAL,lambda doc:TemporalFinalBinding(**doc),TemporalFinalBinding)


def _measurement(rows,metric_id,score,baseline_rule_id,baseline_score,baseline_gain,passed):
    if (type(rows) is not int or not 0<rows<=MAX_ROWS or metric_id not in ("mae","rmse")
            or type(score) not in (int,float) or not math.isfinite(score) or score<0
            or type(passed) is not bool):
        raise ValueError("Temporal receipt requires finite measured registered errors.")
    if baseline_rule_id is None:
        if baseline_score is not None or baseline_gain is not None:
            raise ValueError("Unregistered temporal comparator measurements.")
    elif (baseline_rule_id not in ("constant_mean","constant_median")
          or type(baseline_score) not in (int,float) or not math.isfinite(baseline_score) or baseline_score<0
          or type(baseline_gain) not in (int,float) or not math.isfinite(baseline_gain)
          or baseline_gain!=baseline_score-score):
        raise ValueError("Temporal comparator measurement differs from its exact absolute gain.")


@dataclass(frozen=True)
class TemporalConfirmationReceipt:
    manifest_sha256: str
    authority_sha256: str
    method_sha256: str
    model_sha256: str
    custody_binding_sha256: str
    rows: int
    metric_id: str
    score: float
    baseline_rule_id: str | None
    baseline_score: float | None
    baseline_gain: float | None
    passed: bool
    schema_version: str = _C_RECEIPT
    fixture_only: bool = True
    synthetic: bool = True
    official_evaluation: bool = False
    provider_verified: bool = False

    def __post_init__(self):
        _schema(self.schema_version,_C_RECEIPT)
        for value in (self.manifest_sha256,self.authority_sha256,self.method_sha256,self.model_sha256,
                      self.custody_binding_sha256):_digest(value)
        if self.fixture_only is not True or self.synthetic is not True or self.official_evaluation is not False or self.provider_verified is not False:
            raise ValueError("Stage-2 temporal Confirmation is synthetic fixture only.")
        _measurement(self.rows,self.metric_id,self.score,self.baseline_rule_id,
                     self.baseline_score,self.baseline_gain,self.passed)

    @property
    def receipt_sha256(self):return canonical_sha256(asdict(self))
    @property
    def confirmation_passed(self):return self.passed


@dataclass(frozen=True)
class TemporalFinalReceipt:
    manifest_sha256: str
    final_binding_sha256: str
    authority_sha256: str
    method_sha256: str
    model_sha256: str
    custody_binding_sha256: str
    confirmation_receipt_sha256: str
    prefinal_choice_sha256: str
    final_source_binding_sha256: str
    source_intake_receipt_sha256: str
    rows: int
    metric_id: str
    score: float
    baseline_rule_id: str | None
    baseline_score: float | None
    baseline_gain: float | None
    passed: bool
    schema_version: str = _F_RECEIPT
    fixture_only: bool = True
    synthetic: bool = True
    official_evaluation: bool = False
    provider_verified: bool = False

    def __post_init__(self):
        _schema(self.schema_version,_F_RECEIPT)
        for value in (self.manifest_sha256,self.final_binding_sha256,self.authority_sha256,self.method_sha256,
                      self.model_sha256,self.custody_binding_sha256,self.confirmation_receipt_sha256,
                      self.prefinal_choice_sha256,self.final_source_binding_sha256,self.source_intake_receipt_sha256):
            _digest(value)
        if self.fixture_only is not True or self.synthetic is not True or self.official_evaluation is not False or self.provider_verified is not False:
            raise ValueError("Stage-2 temporal Final is synthetic fixture only.")
        _measurement(self.rows,self.metric_id,self.score,self.baseline_rule_id,
                     self.baseline_score,self.baseline_gain,self.passed)

    @property
    def receipt_sha256(self):return canonical_sha256(asdict(self))
    @property
    def final_gate_passed(self):return self.passed


def _gate(manifest,method,score,baseline_score):
    from .declarative_temporal_method import validate_temporal_method,evaluate_temporal_criterion
    method=validate_temporal_method(method)
    if (type(manifest) is not TemporalJudgeManifest or method.method_sha256!=manifest.method_sha256
            or method.comparison_rule_id!=manifest.baseline_rule_id):
        raise ValueError("Temporal criterion differs from selected and registered method.")
    passed=evaluate_temporal_criterion(method,score,baseline_score)
    return method.metric_id,(None if baseline_score is None else baseline_score-score),passed


def _confirmation_custody(manifest,confirmation_ledger):
    if type(confirmation_ledger) is not CustodyLedger or confirmation_ledger.store_id!=manifest.confirmation_store_id:
        raise ValueError("Temporal Confirmation differs from pinned ledger.")
    return CustodyContext(confirmation_ledger,manifest.family,manifest.edition,manifest.aliases)


def build_temporal_confirmation_receipt(manifest,method,*,confirmation_ledger,rows,score,baseline_score):
    """Assemble exact measured aggregate, not permission or durable result."""
    metric,gain,passed=_gate(manifest,method,score,baseline_score)
    if type(rows) is not int or rows!=manifest.confirmation_rows:
        raise ValueError("Temporal measured Confirmation population differs from registered membership.")
    custody=_confirmation_custody(manifest,confirmation_ledger)
    frozen=manifest.frozen("confirmation",manifest.digest())
    return TemporalConfirmationReceipt(manifest.digest(),manifest.authority_sha256,manifest.method_sha256,
        manifest.model_sha256,custody.binding_sha256(frozen),rows,metric,score,
        manifest.baseline_rule_id,baseline_score,gain,passed)


def verify_temporal_confirmation_receipt(receipt,*,manifest,method,confirmation_ledger,expected_receipt_sha256):
    if type(receipt) is not TemporalConfirmationReceipt or receipt.receipt_sha256!=_digest(expected_receipt_sha256):
        raise ValueError("Temporal Confirmation receipt differs from exact pinned aggregate.")
    fixed=build_temporal_confirmation_receipt(manifest,method,confirmation_ledger=confirmation_ledger,
        rows=receipt.rows,score=receipt.score,baseline_score=receipt.baseline_score)
    if (fixed!=receipt or confirmation_ledger.state(manifest.frozen("confirmation",manifest.digest()))
            !=LedgerState("committed",receipt.receipt_sha256)):
        raise ValueError("No verified matching committed temporal Confirmation receipt.")
    return receipt.receipt_sha256


def build_temporal_final_receipt(manifest,binding,method,*,authority,custody,confirmation_ledger,
                                 confirmation_receipt,rows,score,baseline_score):
    """Assemble final measured aggregate; caller owns single-use reservation."""
    metric,gain,passed=_gate(manifest,method,score,baseline_score)
    if (type(binding) is not TemporalFinalBinding or type(authority) is not TemporalHostAuthority
            or type(custody) is not CustodyContext or type(custody.ledger) is not CustodyLedger
            or type(confirmation_ledger) is not CustodyLedger
            or custody.ledger.path.samefile(confirmation_ledger.path)
            or authority.authority_sha256!=manifest.authority_sha256
            or authority.final_binding.binding_sha256!=manifest.final_source_binding_sha256
            or custody.ledger.store_id!=manifest.final_store_id
            or (custody.family,custody.edition,custody.aliases,custody.holdout_alias_digests)
                !=(manifest.family,manifest.edition,manifest.aliases,manifest.holdout_alias_digests)
            or (binding.requested_model,binding.requested_effort)!=(authority.model,authority.effort)):
        raise ValueError("Temporal final receipt differs from exact host, model or custody.")
    verify_temporal_confirmation_receipt(confirmation_receipt,manifest=manifest,method=method,
        confirmation_ledger=confirmation_ledger,expected_receipt_sha256=binding.confirmation_receipt_sha256)
    if not confirmation_receipt.passed:raise ValueError("Temporal final requires passed committed Confirmation.")
    frozen=binding.frozen(manifest)
    return TemporalFinalReceipt(manifest.digest(),binding.digest(),manifest.authority_sha256,
        manifest.method_sha256,manifest.model_sha256,custody.binding_sha256(frozen),
        confirmation_receipt.receipt_sha256,binding.prefinal_choice_sha256,manifest.final_source_binding_sha256,
        authority.receipt.receipt_sha256,rows,metric,score,manifest.baseline_rule_id,baseline_score,gain,passed)


def verify_temporal_final_receipt(receipt,*,manifest,binding,method,authority,custody,confirmation_ledger,
                                  confirmation_receipt,expected_receipt_sha256):
    if type(receipt) is not TemporalFinalReceipt or receipt.receipt_sha256!=_digest(expected_receipt_sha256):
        raise ValueError("Temporal final receipt differs from exact pinned aggregate.")
    fixed=build_temporal_final_receipt(manifest,binding,method,authority=authority,custody=custody,
        confirmation_ledger=confirmation_ledger,confirmation_receipt=confirmation_receipt,
        rows=receipt.rows,score=receipt.score,baseline_score=receipt.baseline_score)
    if fixed!=receipt or custody.ledger.state(binding.frozen(manifest))!=LedgerState("committed",receipt.receipt_sha256):
        raise ValueError("No verified matching committed temporal final aggregate.")
    return receipt.receipt_sha256


def temporal_confirmation_receipt_json(receipt):return _record(receipt,TemporalConfirmationReceipt)
def temporal_confirmation_receipt_from_json(raw):
    return _parse(raw,_C_RECEIPT,lambda doc:TemporalConfirmationReceipt(**doc),TemporalConfirmationReceipt)
def temporal_final_receipt_json(receipt):return _record(receipt,TemporalFinalReceipt)
def temporal_final_receipt_from_json(raw):
    return _parse(raw,_F_RECEIPT,lambda doc:TemporalFinalReceipt(**doc),TemporalFinalReceipt)
