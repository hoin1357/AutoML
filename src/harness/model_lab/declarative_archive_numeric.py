"""Retrospective archival regression over an evaluator-released Search union.

Only same-period retrospective claims are supported. Observation dates define
chronological separation, not predictor availability or publication history.
No source opening, full source/DEV, Confirmation, final or excluded rows are
accepted. The trusted caller authenticates the exact private receipt and
admission pins; this tool independently checks supplied Search memberships
and measures the LLM's explicit experiments, without choosing a candidate.
"""
from dataclasses import asdict, dataclass
import csv
from hashlib import sha256
import io
import math

import numpy as np

from harness import _llm_json
from harness.contracts.common import canonical_json, canonical_sha256
from .components.estimators import make_standard_estimator
from .declarative_dev import MAX_ACTION_BYTES, training_objectives
from .declarative_limits import MAX_ROWS
from .declarative_temporal_method import TemporalResearchMethod
from .declarative_temporal_numeric import (
    METRICS, TemporalFoldScore, _action, _check_population, _pin, _sha, _validate_model_experiment,
    read_temporal_xy, score_temporal_metric, temporal_baseline_value,
    temporal_engine_digest,
)
from .declarative_archive_plan import (
    ARCHIVE_CLAIM_SCOPE, ArchiveChronologyPlan, parse_archive_boundary_day, parse_archive_observation_day,
)
from .declarative_archive_receipt import ArchivePartitionReceipt, ArchiveFoldMaterialization


_MEASUREMENT_SCHEMA = "archive-search-measurement.v4"
# The same catalog is used by the role packet, Search and frozen artifact checker.
# Explicitly opt in only to objectives supported by the stock inert exporter.
ARCHIVE_MODEL_OBJECTIVES = {
    estimator: tuple(o for o in ("mse", "mae") if o in training_objectives("regression", estimator))
    for estimator in ("linear_regularized", "hist_gbdt")
}


def validate_archive_model_experiment(experiment,allowed_features,target_col):
    return _validate_model_experiment(experiment,allowed_features,target_col,ARCHIVE_MODEL_OBJECTIVES)



@dataclass(frozen=True, repr=False)
class ArchiveSearchRelease:
    """Private Search-only handoff. Original full-source ordinals, not features."""

    dev_receipt: ArchivePartitionReceipt
    folds: tuple[ArchiveFoldMaterialization, ...]
    frozen_search_csv: bytes
    frozen_search_indices: tuple[int, ...]


def _selection_id(kind, plan_sha256, method_sha256, dev_receipt_sha256, experiment_sha256):
    prefix = "archive-candidate-" if kind == "model" else "archive-baseline-"
    return prefix + canonical_sha256({"measurement_kind":kind,"plan_sha256":plan_sha256,
        "method_sha256":method_sha256,"dev_receipt_sha256":dev_receipt_sha256,
        "experiment_sha256":experiment_sha256})[:24]


@dataclass(frozen=True, repr=False)
class ArchiveMeasurementReceipt:
    """Distinct archival measurement; never a prospective temporal result."""

    measurement_kind: str
    selection_id: str
    experiment_json: str
    experiment_sha256: str
    action_sha256: str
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
    engine_sha256: str
    metric_id: str
    seed: int
    fold_scores: tuple[TemporalFoldScore, ...]
    mean_score: float
    worst_score: float
    schema_version: str = _MEASUREMENT_SCHEMA
    official_evaluation: bool = False
    claim_scope: str = ARCHIVE_CLAIM_SCOPE

    def __post_init__(self):
        for digest in (self.experiment_sha256,self.action_sha256,self.source_sha256,self.training_sha256,
                self.training_membership_sha256,self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256,
                self.dev_receipt_sha256,self.authority_sha256,self.method_sha256,self.engine_sha256):
            _pin(digest)
        if (self.schema_version != _MEASUREMENT_SCHEMA or self.official_evaluation is not False
                or self.claim_scope!=ARCHIVE_CLAIM_SCOPE or self.measurement_kind not in {"model","baseline"}
                or self.source_sha256==self.training_sha256
                or self.metric_id not in METRICS or type(self.seed) is not int or not 0<=self.seed<=2**32-1
                or type(self.training_rows) is not int or not 0<self.training_rows<=MAX_ROWS
                or type(self.experiment_json) is not str or not 0<len(self.experiment_json.encode())<=MAX_ACTION_BYTES
                or type(self.fold_scores) is not tuple or not 2<=len(self.fold_scores)<=5
                or any(type(item) is not TemporalFoldScore for item in self.fold_scores)
                or tuple(item.fold_id for item in self.fold_scores)!=tuple(f"fold-{i+1}" for i in range(len(self.fold_scores)))
                or any(item.training_rows+item.validation_rows>self.training_rows for item in self.fold_scores)):
            raise ValueError("Invalid retrospective archive Search measurement receipt.")
        for item in self.fold_scores:
            item.__post_init__()
        experiment=self.experiment
        if (type(experiment) is not dict or canonical_json(experiment).decode()!=self.experiment_json
                or canonical_sha256(experiment)!=self.experiment_sha256
                or self.selection_id!=_selection_id(self.measurement_kind,self.plan_sha256,self.method_sha256,
                                                   self.dev_receipt_sha256,self.experiment_sha256)):
            raise ValueError("Archive measurement differs from its exact experiment identity.")
        scores=[item.score for item in self.fold_scores]
        if (type(self.mean_score) is not float or type(self.worst_score) is not float
                or not math.isfinite(self.mean_score) or not math.isfinite(self.worst_score)
                or self.mean_score!=sum(scores)/len(scores) or self.worst_score!=max(scores)):
            raise ValueError("Archive aggregate must equal its measured folds.")

    @property
    def experiment(self):
        return _llm_json.loads(self.experiment_json)

    @property
    def measurement_sha256(self):
        return canonical_sha256(asdict(self))

    def role_facts(self):
        # Neither row positions, row data, private pins nor counts outside
        # the supplied Search populations belong in the research role.
        return {"measurement_kind":self.measurement_kind,"selection_id":self.selection_id,
                ("candidate_id" if self.measurement_kind=="model" else "baseline_id"):self.selection_id,
                "experiment":self.experiment,"metric_id":self.metric_id,"minimize":True,
                "fold_count":len(self.fold_scores),"search_rows":self.training_rows,
                "fold_scores":[asdict(item) for item in self.fold_scores],
                "mean_score":self.mean_score,"worst_score":self.worst_score,"official_evaluation":False,
                "claim_scope":self.claim_scope}


def _checked_plan_method(plan, method, expected_plan_sha256, expected_method_sha256):
    if type(plan) is not ArchiveChronologyPlan or type(method) is not TemporalResearchMethod:
        raise ValueError("Require exact typed archive chronology plan and its admitted research method.")
    try:
        plan=ArchiveChronologyPlan.model_validate(plan.model_dump(mode="json"))
        method=TemporalResearchMethod.model_validate(method.model_dump(mode="json"))
    except (ValueError,TypeError,KeyError):
        raise ValueError("Invalid admitted archive chronology plan or method.") from None
    # A reviewed calendar predictor may also be part of a physical grain.
    # Descriptor eligibility is verified pre-body and bound by the admitted
    # plan/receipt; this numeric tool never infers meaning from key names.
    if (plan.claim_scope!=ARCHIVE_CLAIM_SCOPE or plan.plan_sha256!=_pin(expected_plan_sha256)
            or method.method_sha256!=_pin(expected_method_sha256)
            or plan.method.method_sha256!=method.method_sha256
            or set(plan.feature_cols)&{plan.target_col,plan.observation_date_col}):
        raise ValueError("Archive plan, protected columns or method differ from admission.")
    return plan,method


def _validate_fold_projection(release,plan):
    """Check existing membership only; dates are not availability clocks."""
    receipt=release.dev_receipt
    frozen=set(release.frozen_search_indices)
    trains=[];validations=[];used=set();evaluated=set()
    for fold,commit,window in zip(release.folds,receipt.folds,plan.search_windows,strict=True):
        if (type(fold) is not ArchiveFoldMaterialization or fold.fold_id!=commit.fold_id
                or window.fold_id!=commit.fold_id or window.train_cutoff!=commit.train_cutoff
                or window.validation_start!=commit.validation_start or window.validation_end!=commit.validation_end):
            raise ValueError("Archive fold order or observation windows differ from admission.")
        for raw,indices,pop in ((fold.training_csv,fold.training_indices,commit.training),
                                (fold.validation_csv,fold.validation_indices,commit.validation)):
            _check_population(raw,indices,pop,receipt.full_source.rows)
        train,valid=set(fold.training_indices),set(fold.validation_indices)
        if train&valid or evaluated&valid or not (train|valid)<=frozen:
            raise ValueError("Archive fold membership is outside the admitted Search union.")
        used.update(train|valid);evaluated.update(valid);trains.append(train);validations.append(valid)
    if used!=frozen:
        raise ValueError("Frozen archive Search must equal the exact union of admitted fold memberships.")

    # Registered boundaries are ISO calendar days; only actual observation
    # strings use the explicitly admitted physical format. A printed local
    # timestamp contributes its printed day (never a guessed instant), while
    # its exact original text remains the physical grain and CSV commitment.
    freeze=parse_archive_boundary_day(plan.freeze_cutoff)
    windows=[(parse_archive_boundary_day(w.train_cutoff),parse_archive_boundary_day(w.validation_start),
              parse_archive_boundary_day(w.validation_end)) for w in plan.search_windows]
    memberships=[frozen,*[indices for pair in zip(trains,validations,strict=True) for indices in pair]]
    hashers=[sha256() for _ in memberships];sizes=[0 for _ in memberships]
    grain_seen=set()
    try:
        with (io.TextIOWrapper(io.BytesIO(release.frozen_search_csv),encoding="utf-8-sig",newline="") as source,
              io.StringIO(newline="") as row_buffer):
            reader=csv.reader(source,strict=True);writer=csv.writer(row_buffer,lineterminator="\r\n")
            header=next(reader)
            required={plan.target_col,*plan.feature_cols,*plan.grain_columns,plan.observation_date_col}
            if not required<=set(header):
                raise ValueError("Approved archival physical columns are absent.")
            positions={name:header.index(name) for name in required}
            def encode(row):
                row_buffer.seek(0);row_buffer.truncate();writer.writerow(row)
                return row_buffer.getvalue().encode("utf-8")
            encoded=encode(header)
            for i,hasher in enumerate(hashers):
                hasher.update(encoded);sizes[i]=len(encoded)
            for ordinal,row in zip(release.frozen_search_indices,reader,strict=True):
                observation=parse_archive_observation_day(row[positions[plan.observation_date_col]],plan.clock_format)
                if not observation<freeze:
                    raise ValueError("Search observation is outside the admitted retrospective period.")
                if plan.grain_columns:
                    key=[row[positions[col]] for col in plan.grain_columns]
                    ident=sha256(canonical_json(key)).digest()
                    if any(not val.strip() for val in key) or ident in grain_seen:
                        raise ValueError("Archive Search physical observation grain is incomplete or repeated.")
                    grain_seen.add(ident)
                for (cutoff,start,end),train,valid in zip(windows,trains,validations,strict=True):
                    if ((ordinal in train)!=(observation<cutoff) or (ordinal in valid)!=(start<=observation<end)):
                        raise ValueError("Supplied fold membership disagrees with registered observation dates.")
                encoded=encode(row)
                for i,indices in enumerate(memberships):
                    if ordinal in indices:
                        sizes[i]+=len(encoded);hashers[i].update(encoded)
    except (ValueError,csv.Error,UnicodeError,TypeError,KeyError,OverflowError,StopIteration):
        raise ValueError("Archive Search projection could not be verified.") from None
    expected=[release.frozen_search_csv,*[raw for fold in release.folds for raw in (fold.training_csv,fold.validation_csv)]]
    if any(h.hexdigest()!=_sha(raw) or size!=len(raw) for h,size,raw in zip(hashers,sizes,expected,strict=True)):
        raise ValueError("Released archive fold bytes do not match the exact ordered Search projection.")


def validate_archive_search_release(release,plan,method,*,expected_dev_receipt_sha256,
                                    expected_plan_sha256,expected_method_sha256,expected_authority_sha256):
    """Trusted app check; no row values returned and no inferred availability."""
    _pin(expected_authority_sha256)
    plan,method=_checked_plan_method(plan,method,expected_plan_sha256,expected_method_sha256)
    if type(release) is not ArchiveSearchRelease or type(release.dev_receipt) is not ArchivePartitionReceipt:
        raise ValueError("Require an exact evaluator-released archival Search-only bundle.")
    receipt=release.dev_receipt
    receipt.__post_init__()
    if (receipt.receipt_sha256!=_pin(expected_dev_receipt_sha256)
            or receipt.plan_sha256!=plan.plan_sha256 or receipt.claim_scope!=ARCHIVE_CLAIM_SCOPE
            or any(getattr(receipt,name)!=getattr(plan,name) for name in (
                "clock_format","observation_date_col","freeze_cutoff","confirmation_start","confirmation_end",
                "final_start","final_end"))
            or type(release.folds) is not tuple or len(release.folds)!=len(receipt.folds)
            or len(release.folds)!=len(plan.search_windows)):
        raise ValueError("Archive Search-only release differs from its admitted receipt and plan.")
    _check_population(release.frozen_search_csv,release.frozen_search_indices,
                      receipt.frozen_search,receipt.full_source.rows)
    _validate_fold_projection(release,plan)
    return plan,method


def _measure(kind,action_json,release,plan,method,**pins):
    plan,method=validate_archive_search_release(release,plan,method,**pins)
    action,experiment,spec=_action(action_json,kind,plan,method,model_validator=validate_archive_model_experiment)
    receipt=release.dev_receipt;engine=temporal_engine_digest();scores=[]
    for fold,commit in zip(release.folds,receipt.folds,strict=True):
        features=spec.features if kind=="model" else ()
        X,y=read_temporal_xy(fold.training_csv,features,plan.target_col,commit.training.rows)
        Xv,yv=read_temporal_xy(fold.validation_csv,features,plan.target_col,commit.validation.rows)
        try:
            if kind=="model":
                model=make_standard_estimator(spec.estimator_id,task="regression",objective=spec.objective,
                                              seed=method.seed,params=spec.params)
                model.fit(X,y);pred=model.predict(Xv)
            else:
                pred=np.full(len(yv),temporal_baseline_value(spec,y),dtype=float)
            score=score_temporal_metric(method.metric_id,yv,pred)
        except Exception:
            raise ValueError("Archive Search fit, inference or metric failed on its locked folds.") from None
        scores.append(TemporalFoldScore(fold.fold_id,commit.training.rows,commit.validation.rows,score))
    if temporal_engine_digest()!=engine:
        raise ValueError("Numeric engine changed while archive Search was executing.")
    exp_hash=canonical_sha256(experiment)
    return ArchiveMeasurementReceipt(kind,_selection_id(kind,plan.plan_sha256,method.method_sha256,
        receipt.receipt_sha256,exp_hash),canonical_json(experiment).decode(),exp_hash,canonical_sha256(action),
        receipt.full_source.csv_sha256,receipt.frozen_search.csv_sha256,receipt.frozen_search.membership_sha256,
        receipt.frozen_search.rows,plan.plan_sha256,receipt.descriptor_sha256,receipt.role_evidence_sha256,
        receipt.receipt_sha256,pins["expected_authority_sha256"],method.method_sha256,engine,method.metric_id,
        method.seed,tuple(scores),sum(item.score for item in scores)/len(scores),max(item.score for item in scores))


def measure_archive_search(action_json:bytes,release:ArchiveSearchRelease,plan:ArchiveChronologyPlan,
                           method:TemporalResearchMethod,*,expected_dev_receipt_sha256:str,expected_plan_sha256:str,
                           expected_method_sha256:str,expected_authority_sha256:str) -> ArchiveMeasurementReceipt:
    return _measure("model",action_json,release,plan,method,expected_dev_receipt_sha256=expected_dev_receipt_sha256,
        expected_plan_sha256=expected_plan_sha256,expected_method_sha256=expected_method_sha256,
        expected_authority_sha256=expected_authority_sha256)


def measure_archive_baseline(action_json:bytes,release:ArchiveSearchRelease,plan:ArchiveChronologyPlan,
                             method:TemporalResearchMethod,*,expected_dev_receipt_sha256:str,expected_plan_sha256:str,
                             expected_method_sha256:str,expected_authority_sha256:str) -> ArchiveMeasurementReceipt:
    return _measure("baseline",action_json,release,plan,method,expected_dev_receipt_sha256=expected_dev_receipt_sha256,
        expected_plan_sha256=expected_plan_sha256,expected_method_sha256=expected_method_sha256,
        expected_authority_sha256=expected_authority_sha256)
