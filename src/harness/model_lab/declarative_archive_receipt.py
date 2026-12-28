"""Distinct v4 commitments for retrospective single-source chronology.

One low-level combined intake reservation binds the original raw and
normalized publisher body plus its early/final slices. The separate archive
receipt binds the exact chronology and Search/Confirmation/excluded
memberships; it is neither a static combined assessment nor a separated
temporal/as-of forecast. No source opening, scoring, or new ledger occurs
here.
"""
from dataclasses import asdict, dataclass
import csv
import hashlib
import io
import re

from harness import _llm_json
from harness.contracts.common import canonical_json,canonical_sha256
from harness.source_intake_reservation import (
    ApprovedSource,CombinedDerivation,CombinedSourceIntakeReceipt,SourceIntakeLedger,
)
from .declarative_limits import MAX_DATA_BYTES,validate_csv_bounds,validate_shape_bounds
from .declarative_temporal_receipt import TemporalPopulation,_indices,_snapshot

STUDY_MODE="retrospective_same_period_archive"
_PARTITION="archive-partition-receipt.v4"
_SOURCE="archive-source-receipt.v4"
_MAX_RECORD=4*1024*1024


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}",value):
        raise ValueError("Require exact archive content commitment.")
    return value


def _sha(value):return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True,repr=False)
class ArchiveFoldMaterialization:
    fold_id:str
    training_indices:tuple[int,...]
    validation_indices:tuple[int,...]
    training_csv:bytes
    validation_csv:bytes


@dataclass(frozen=True)
class ArchiveFoldReceipt:
    fold_id:str
    train_cutoff:str
    validation_start:str
    validation_end:str
    training:TemporalPopulation
    validation:TemporalPopulation

    def __post_init__(self):
        if (type(self.fold_id) is not str or not self.fold_id
                or any(type(value) is not str or not value or len(value)>20 for value in
                       (self.train_cutoff,self.validation_start,self.validation_end))
                or type(self.training) is not TemporalPopulation or self.training.rows<=0
                or type(self.validation) is not TemporalPopulation or self.validation.rows<=0
                or self.training.membership_sha256==self.validation.membership_sha256
                or self.training.csv_sha256==self.validation.csv_sha256):
            raise ValueError("Invalid exact archive fold commitments.")


@dataclass(frozen=True,repr=False)
class ArchivePartitionReceipt:
    full_source:TemporalPopulation
    full_development:TemporalPopulation
    plan_sha256:str
    descriptor_sha256:str
    role_evidence_sha256:str
    clock_format:str
    observation_date_col:str
    freeze_cutoff:str
    confirmation_start:str
    confirmation_end:str
    final_start:str
    final_end:str
    folds:tuple[ArchiveFoldReceipt,...]
    frozen_search:TemporalPopulation
    confirmation:TemporalPopulation
    excluded:TemporalPopulation
    final:TemporalPopulation
    study_mode:str=STUDY_MODE
    schema_version:str=_PARTITION

    def __post_init__(self):
        # The declared clock format describes physical observation values,
        # not the chronology boundaries in the commitment. All boundaries
        # are ISO calendar days, including local-timestamp archives; no
        # conversion to UTC or change to physical grain is implied.
        from .declarative_archive_plan import ARCHIVE_OBSERVATION_DAY_FORMATS,parse_archive_boundary_day
        for value in (self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256):_digest(value)
        all_pop=(self.full_source,self.full_development,self.frozen_search,self.confirmation,self.excluded,self.final)
        if (self.study_mode!=STUDY_MODE or self.schema_version!=_PARTITION
                or type(self.clock_format) is not str
                or self.clock_format not in ARCHIVE_OBSERVATION_DAY_FORMATS
                or type(self.observation_date_col) is not str or not self.observation_date_col
                or any(type(p) is not TemporalPopulation for p in all_pop)
                or any(p.rows<=0 for p in (*all_pop[:4],self.final))
                or self.full_source.rows!=self.full_development.rows+self.final.rows
                or self.full_development.rows!=self.frozen_search.rows+self.confirmation.rows+self.excluded.rows
                or self.full_source.membership_sha256!=canonical_sha256(list(range(self.full_source.rows)))
                or len({p.membership_sha256 for p in all_pop})!=len(all_pop)
                or len({p.csv_sha256 for p in all_pop})!=len(all_pop)
                or type(self.folds) is not tuple or not 2<=len(self.folds)<=5
                or any(type(fold) is not ArchiveFoldReceipt for fold in self.folds)
                or tuple(f.fold_id for f in self.folds)!=tuple(f"fold-{i}" for i in range(1,len(self.folds)+1))):
            raise ValueError("Invalid disjoint exhaustive archive population receipt.")
        freeze,c_start,c_end,final_start,final_end=map(parse_archive_boundary_day,(self.freeze_cutoff,self.confirmation_start,
            self.confirmation_end,self.final_start,self.final_end))
        if not freeze<=c_start<c_end<=final_start<final_end:
            raise ValueError("Archive chronology differs from retrospective registered windows.")
        prev_train,prev_end=None,None
        for fold in self.folds:
            train,start,end=map(parse_archive_boundary_day,(fold.train_cutoff,fold.validation_start,fold.validation_end))
            if (not train<=start<end<=freeze or (prev_train is not None and train<=prev_train)
                    or (prev_end is not None and start<prev_end)
                    or fold.training.rows+fold.validation.rows>self.frozen_search.rows):
                raise ValueError("Archive fold timing or population differs from registered Search.")
            prev_train,prev_end=train,end
        if sum(f.validation.rows for f in self.folds)>self.frozen_search.rows:
            raise ValueError("Archive validation rows exceed frozen Search.")

    @property
    def development_sha256(self):return self.full_development.csv_sha256
    @property
    def receipt_sha256(self):return canonical_sha256(asdict(self))
    @property
    def claim_scope(self):return self.study_mode


def build_archive_partition_receipt(*,plan,normalized_csv,expected_full_sha256,expected_plan_sha256,
        descriptor_sha256,role_evidence_sha256,development_csv,development_indices,final_csv,final_indices,
        folds,frozen_search_csv,frozen_search_indices,confirmation_csv,confirmation_indices,excluded_csv,excluded_indices):
    """Check trusted kernel-selected global ordinals and exact CRLF projections.

    The chronology kernel decides eligibility against the registered plan.
    This independently checks membership algebra and byte commitments once
    at intake; later publication needs only the sealed receipt metadata.
    """
    from .declarative_archive_plan import ArchiveChronologyPlan
    if type(plan) is not ArchiveChronologyPlan:
        raise ValueError("Require exact retrospective archive plan.")
    plan=ArchiveChronologyPlan.model_validate(plan.model_dump(mode="json"))
    _digest(descriptor_sha256);_digest(role_evidence_sha256)
    _snapshot(normalized_csv)
    if _sha(normalized_csv)!=_digest(expected_full_sha256) or plan.plan_sha256!=_digest(expected_plan_sha256):
        raise ValueError("Archive source/plan differs from exact registered commitment.")
    count=validate_csv_bounds(normalized_csv,max_header_chars=256)
    if (type(folds) is not tuple or len(folds)!=len(plan.search_windows)
            or any(type(f) is not ArchiveFoldMaterialization for f in folds)
            or tuple(f.fold_id for f in folds)!=tuple(w.fold_id for w in plan.search_windows)):
        raise ValueError("Require exact registered archive Search fold identities.")
    early=_indices(development_indices,count);held=_indices(final_indices,count)
    frozen=_indices(frozen_search_indices,count);confirmation=_indices(confirmation_indices,count)
    excluded=_indices(excluded_indices,count,nonempty=False)
    if (early&held or early|held!=set(range(count)) or frozen&confirmation or frozen&excluded
            or confirmation&excluded or frozen|confirmation|excluded!=early):
        raise ValueError("Archive early/final and Search/C/excluded memberships must be disjoint and exhaustive.")
    populations=[("early",development_indices,development_csv),("final",final_indices,final_csv),
        ("frozen",frozen_search_indices,frozen_search_csv),("confirmation",confirmation_indices,confirmation_csv),
        ("excluded",excluded_indices,excluded_csv)]
    used,validation_seen=set(),set()
    for i,fold in enumerate(folds):
        a=_indices(fold.training_indices,count);b=_indices(fold.validation_indices,count)
        if a&b or b&validation_seen or not (a|b)<=frozen:
            raise ValueError("Archive fold overlap/outside frozen Search.")
        used.update(a|b);validation_seen.update(b)
        populations += [(("train",i),fold.training_indices,fold.training_csv),
                        (("val",i),fold.validation_indices,fold.validation_csv)]
    if used!=frozen:
        raise ValueError("Archive frozen Search must be exact union of registered folds.")
    for _,_,raw in populations:_snapshot(raw)
    sets=[set(pos) for _,pos,_ in populations]
    hashes=[hashlib.sha256() for _ in populations];sizes=[0 for _ in populations]
    with (io.TextIOWrapper(io.BytesIO(normalized_csv),encoding="utf-8-sig",newline="") as stream,
          io.StringIO(newline="") as buffer):
        reader=csv.reader(stream,strict=True);writer=csv.writer(buffer,lineterminator="\r\n")
        def encode(row):
            buffer.seek(0);buffer.truncate();writer.writerow(row);return buffer.getvalue().encode()
        header=next(reader);prefix=encode(header)
        for i,h in enumerate(hashes):h.update(prefix);sizes[i]=len(prefix)
        seen=0
        for ordinal,row in enumerate(reader):
            encoded=encode(row);seen+=1
            for i,pos in enumerate(sets):
                if ordinal in pos:
                    sizes[i]+=len(encoded)
                    if sizes[i]>MAX_DATA_BYTES:raise ValueError("Archive projection exceeds byte limit.")
                    hashes[i].update(encoded)
        if seen!=count:raise ValueError("Archive logical row framing differs.")
    result={}
    for i,(key,pos,raw) in enumerate(populations):
        digest=hashes[i].hexdigest()
        if pos:validate_shape_bounds(len(pos),len(header),sizes[i])
        if len(raw)!=sizes[i] or _sha(raw)!=digest:raise ValueError("Archive snapshot differs from exact row projection.")
        result[key]=TemporalPopulation(len(pos),digest,canonical_sha256(list(pos)))
    receipts=tuple(ArchiveFoldReceipt(w.fold_id,w.train_cutoff,w.validation_start,w.validation_end,
        result[("train",i)],result[("val",i)]) for i,w in enumerate(plan.search_windows))
    return ArchivePartitionReceipt(TemporalPopulation(count,expected_full_sha256,canonical_sha256(list(range(count)))),
        result["early"],plan.plan_sha256,descriptor_sha256,role_evidence_sha256,plan.clock_format,plan.observation_date_col,
        plan.freeze_cutoff,plan.confirmation_start,plan.confirmation_end,plan.final_start,plan.final_end,
        receipts,result["frozen"],result["confirmation"],result["excluded"],result["final"])


@dataclass(frozen=True,repr=False)
class ArchiveSourceReceipt:
    intake_receipt:CombinedSourceIntakeReceipt
    partition_receipt:ArchivePartitionReceipt
    holdout_alias_digests:tuple[str,...]
    study_mode:str=STUDY_MODE
    schema_version:str=_SOURCE

    def __post_init__(self):
        if (type(self.intake_receipt) is not CombinedSourceIntakeReceipt
                or type(self.partition_receipt) is not ArchivePartitionReceipt
                or self.study_mode!=STUDY_MODE or self.schema_version!=_SOURCE
                or type(self.holdout_alias_digests) is not tuple or len(self.holdout_alias_digests)>100):
            raise ValueError("Require distinct versioned archive source receipt.")
        source,p=self.intake_receipt,self.partition_receipt
        d=source.derivation
        if ((source.normalized_sha256,d.development_sha256,d.holdout_sha256,d.full_rows,d.development_rows,
             d.holdout_rows,d.development_membership_sha256,d.holdout_membership_sha256,d.plan_sha256,d.role_evidence_sha256)
                !=(p.full_source.csv_sha256,p.full_development.csv_sha256,p.final.csv_sha256,p.full_source.rows,
                   p.full_development.rows,p.final.rows,p.full_development.membership_sha256,p.final.membership_sha256,
                   p.plan_sha256,p.role_evidence_sha256)
                or source.source.descriptor_sha256!=p.descriptor_sha256):
            raise ValueError("Archive source intake differs from exact chronological derivation.")
        for value in self.holdout_alias_digests:_digest(value)
        aliases=set(self.holdout_alias_digests)
        early={p.full_development.csv_sha256,p.frozen_search.csv_sha256,p.confirmation.csv_sha256,
               p.excluded.csv_sha256}
        for fold in p.folds:early.update((fold.training.csv_sha256,fold.validation.csv_sha256))
        if (len(aliases)!=len(self.holdout_alias_digests)
                or not {source.raw_sha256,source.normalized_sha256}<=aliases
                or aliases & (early|{p.final.csv_sha256,source.custody_artifact_sha256})
                or p.final.csv_sha256 in early):
            raise ValueError("Archive held aliases must bind full original but never early/final primary or model inputs.")
        object.__setattr__(self,"holdout_alias_digests",tuple(sorted(aliases)))

    @property
    def receipt_sha256(self):return canonical_sha256(asdict(self))
    @property
    def underlying_receipt_sha256(self):return self.intake_receipt.receipt_sha256
    @property
    def source(self):return self.intake_receipt.source
    @property
    def store_id(self):return self.intake_receipt.store_id
    @property
    def attempt_id(self):return self.intake_receipt.attempt_id
    @property
    def raw_sha256(self):return self.intake_receipt.raw_sha256
    @property
    def normalized_sha256(self):return self.intake_receipt.normalized_sha256
    @property
    def custody_artifact_sha256(self):return self.intake_receipt.custody_artifact_sha256
    @property
    def holdout_sha256(self):return self.partition_receipt.final.csv_sha256
    @property
    def development_sha256(self):return self.partition_receipt.development_sha256
    @property
    def claim_scope(self):return self.study_mode


def verify_archive_source_receipt(receipt,*,intake_ledger,expected_receipt_sha256):
    if (type(receipt) is not ArchiveSourceReceipt or type(intake_ledger) is not SourceIntakeLedger
            or receipt.receipt_sha256!=_digest(expected_receipt_sha256)
            or receipt.store_id!=intake_ledger.store_id
            or intake_ledger.verify_combined_receipt(receipt.intake_receipt)!=receipt.underlying_receipt_sha256):
        raise ValueError("No verified exact committed original archive receipt.")
    return receipt.receipt_sha256


def _json(value,t):
    if type(value) is not t:raise ValueError("Require exact v4 archive record.")
    encoded=canonical_json(asdict(value))
    if not 0<len(encoded)<=_MAX_RECORD:raise ValueError("Archive metadata exceeds bounds.")
    return encoded


def archive_partition_receipt_json(value):return _json(value,ArchivePartitionReceipt)
def archive_partition_receipt_from_json(raw):
    try:
        if type(raw) is not bytes or not 0<len(raw)<=_MAX_RECORD:raise ValueError
        doc=_llm_json.loads(raw)
        if doc.get("schema_version")!=_PARTITION:raise ValueError
        for name in ("full_source","full_development","frozen_search","confirmation","excluded","final"):
            doc[name]=TemporalPopulation(**doc[name])
        if type(doc["folds"]) is not list:raise ValueError
        doc["folds"]=tuple(ArchiveFoldReceipt(**{**row,"training":TemporalPopulation(**row["training"]),
            "validation":TemporalPopulation(**row["validation"])}) for row in doc["folds"])
        value=ArchivePartitionReceipt(**doc)
        if archive_partition_receipt_json(value)!=raw:raise ValueError
        return value
    except (ValueError,TypeError,AttributeError,KeyError,RecursionError,UnicodeError,OverflowError):
        raise ValueError("Invalid/noncanonical archive partition receipt.") from None


def archive_source_receipt_json(value):return _json(value,ArchiveSourceReceipt)
def archive_source_receipt_from_json(raw):
    try:
        if type(raw) is not bytes or not 0<len(raw)<=_MAX_RECORD:raise ValueError
        doc=_llm_json.loads(raw)
        if doc.get("schema_version")!=_SOURCE:raise ValueError
        doc["partition_receipt"]=archive_partition_receipt_from_json(canonical_json(doc["partition_receipt"]))
        intake=doc["intake_receipt"];source=intake["source"]
        if type(source["aliases"]) is not list or type(doc["holdout_alias_digests"]) is not list:raise ValueError
        intake["source"]=ApprovedSource(**{**source,"aliases":tuple(source["aliases"])})
        intake["derivation"]=CombinedDerivation(**intake["derivation"])
        doc["intake_receipt"]=CombinedSourceIntakeReceipt(**intake)
        doc["holdout_alias_digests"]=tuple(doc["holdout_alias_digests"])
        value=ArchiveSourceReceipt(**doc)
        if archive_source_receipt_json(value)!=raw:raise ValueError
        return value
    except (ValueError,TypeError,AttributeError,KeyError,RecursionError,UnicodeError,OverflowError):
        raise ValueError("Invalid/noncanonical archive source receipt.") from None


def archive_known_source_keys(receipt):
    if type(receipt) is not ArchiveSourceReceipt:raise ValueError("Require exact archive source receipt.")
    p=receipt.partition_receipt
    keys=receipt.source._keys()
    keys.update("content:"+value for value in (receipt.raw_sha256,receipt.normalized_sha256,
        receipt.holdout_sha256,*receipt.holdout_alias_digests))
    populations=[p.full_development,p.frozen_search,p.confirmation,p.excluded]
    for fold in p.folds:populations.extend((fold.training,fold.validation))
    keys.update("content:"+item.csv_sha256 for item in populations if item.rows>0)
    return frozenset(keys)
