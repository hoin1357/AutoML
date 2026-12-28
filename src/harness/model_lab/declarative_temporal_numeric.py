"""Trusted numeric temporal Search operations over evaluator-released Search only.

No full DEV, excluded, Confirmation or final source rows are accepted. The
trusted caller must independently authenticate the private release, plan,
method and authority pins. Exact Search memberships and slice bytes are
verified from the frozen Search union, never reconstructed from held data or
changed to suit a model. Measurements are real fold aggregates, not choices
or evaluation authority.
"""
from dataclasses import asdict, dataclass
import csv
from datetime import timedelta
from hashlib import sha256
import io
import math
import re

import numpy as np

from harness import _llm_json
from harness.contracts.common import canonical_json, canonical_sha256
from .components.estimators import make_standard_estimator
from .declarative_dev import MAX_ACTION_BYTES, parameter_limits
from .declarative_limits import MAX_DATA_BYTES, MAX_ROWS, MAX_FEATURES, validate_csv_bounds
from .declarative_temporal_method import TemporalResearchMethod
from .declarative_temporal_partition import parse_temporal_numeric
from .declarative_temporal_plan import TemporalFinalSplitPlan, parse_temporal_clock
from .declarative_temporal_receipt import (
    TemporalClockBinding, TemporalDevReceipt, TemporalFoldMaterialization, TemporalPopulation,
)


METRICS = frozenset({"mae","rmse"})
BASELINES = frozenset({"constant_mean","constant_median"})
MODEL_OBJECTIVES = {"linear_regularized":frozenset({"mse"}), "hist_gbdt":frozenset({"mse","mae"})}
_MEASUREMENT_SCHEMA = "temporal-search-measurement.v1"


def _pin(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Require an exact temporal artifact digest.")
    return value


def _sha(data):
    return sha256(data).hexdigest()


def temporal_engine_digest():
    """Pin the exact current source and numeric engine dependency build."""
    from . import referee
    return referee._engine_digest()


@dataclass(frozen=True, repr=False)
class TemporalSearchRelease:
    """Private evaluator-to-app handoff; no held/excluded row bytes or ordinals."""

    dev_receipt: TemporalDevReceipt
    folds: tuple[TemporalFoldMaterialization,...]
    frozen_search_csv: bytes
    frozen_search_indices: tuple[int,...]


@dataclass(frozen=True)
class TemporalFoldScore:
    fold_id: str
    training_rows: int
    validation_rows: int
    score: float

    def __post_init__(self):
        if (type(self.fold_id) is not str or not self.fold_id
                or type(self.training_rows) is not int or not 0 < self.training_rows <= MAX_ROWS
                or type(self.validation_rows) is not int or not 0 < self.validation_rows <= MAX_ROWS
                or type(self.score) is not float or not math.isfinite(self.score) or self.score < 0):
            raise ValueError("Invalid bounded temporal fold measurement.")


def _selection_id(kind, plan_sha256, method_sha256, dev_receipt_sha256, experiment_sha256):
    prefix = "temporal-candidate-" if kind == "model" else "temporal-baseline-"
    return prefix + canonical_sha256({"measurement_kind":kind, "plan_sha256":plan_sha256,
        "method_sha256":method_sha256,"dev_receipt_sha256":dev_receipt_sha256,
        "experiment_sha256":experiment_sha256})[:24]


@dataclass(frozen=True, repr=False)
class TemporalMeasurementReceipt:
    """Private exact measured artifact; role_facts is its only role projection."""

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
    fold_scores: tuple[TemporalFoldScore,...]
    mean_score: float
    worst_score: float
    schema_version: str = _MEASUREMENT_SCHEMA
    official_evaluation: bool = False

    def __post_init__(self):
        for digest in (self.experiment_sha256,self.action_sha256,self.source_sha256,self.training_sha256,
                self.training_membership_sha256,self.plan_sha256,self.descriptor_sha256,self.role_evidence_sha256,
                self.dev_receipt_sha256,self.authority_sha256,self.method_sha256,self.engine_sha256):
            _pin(digest)
        if (self.schema_version != _MEASUREMENT_SCHEMA or self.official_evaluation is not False
                or self.measurement_kind not in {"model","baseline"}
                or self.metric_id not in METRICS or type(self.seed) is not int or not 0<=self.seed<=2**32-1
                or type(self.training_rows) is not int or not 0<self.training_rows<=MAX_ROWS
                or type(self.experiment_json) is not str or not 0<len(self.experiment_json.encode())<=MAX_ACTION_BYTES
                or type(self.fold_scores) is not tuple or not 2<=len(self.fold_scores)<=5
                or any(type(item) is not TemporalFoldScore for item in self.fold_scores)
                or len({item.fold_id for item in self.fold_scores})!=len(self.fold_scores)
                or any(item.training_rows+item.validation_rows>self.training_rows for item in self.fold_scores)):
            raise ValueError("Invalid temporal Search measurement receipt.")
        experiment=self.experiment
        if (type(experiment) is not dict or canonical_json(experiment).decode()!=self.experiment_json
                or canonical_sha256(experiment)!=self.experiment_sha256
                or self.selection_id!=_selection_id(self.measurement_kind,self.plan_sha256,self.method_sha256,
                                                   self.dev_receipt_sha256,self.experiment_sha256)):
            raise ValueError("Temporal measurement differs from its exact experiment identity.")
        scores=[item.score for item in self.fold_scores]
        if (type(self.mean_score) is not float or type(self.worst_score) is not float
                or not math.isfinite(self.mean_score) or not math.isfinite(self.worst_score)
                or self.mean_score!=sum(scores)/len(scores) or self.worst_score!=max(scores)):
            raise ValueError("Temporal aggregate must equal its measured folds.")

    @property
    def experiment(self):
        return _llm_json.loads(self.experiment_json)

    @property
    def measurement_sha256(self):
        return canonical_sha256(asdict(self))

    def role_facts(self):
        # No row positions, clock values, predictions, private authority,
        # content hashes, held counts or held score.
        return {"measurement_kind":self.measurement_kind,"selection_id":self.selection_id,
                ("candidate_id" if self.measurement_kind=="model" else "baseline_id"):self.selection_id,
                "experiment":self.experiment,"metric_id":self.metric_id,"minimize":True,
                "fold_count":len(self.fold_scores),"search_rows":self.training_rows,
                "fold_scores":[asdict(item) for item in self.fold_scores],
                "mean_score":self.mean_score,"worst_score":self.worst_score,"official_evaluation":False}


def _check_population(raw, indices, population, full_rows):
    if (type(population) is not TemporalPopulation or type(indices) is not tuple
            or not indices or len(indices)!=population.rows
            or any(type(i) is not int or not 0<=i<full_rows for i in indices)
            or tuple(sorted(set(indices)))!=indices
            or canonical_sha256(list(indices))!=population.membership_sha256
            or type(raw) is not bytes or not 0<len(raw)<=MAX_DATA_BYTES
            or _sha(raw)!=population.csv_sha256
            or validate_csv_bounds(raw,max_header_chars=256)!=population.rows):
        raise ValueError("Temporal Search slice differs from its exact admitted population.")


def _checked_plan_method(plan, method, expected_plan_sha256, expected_method_sha256):
    if type(plan) is not TemporalFinalSplitPlan or type(method) is not TemporalResearchMethod:
        raise ValueError("Require exact typed temporal plan and research method.")
    try:
        plan=TemporalFinalSplitPlan.model_validate(plan.model_dump(mode="json"))
        method=TemporalResearchMethod.model_validate(method.model_dump(mode="json"))
    except (ValueError, TypeError, KeyError):
        raise ValueError("Invalid admitted temporal plan or method.") from None
    if plan.plan_sha256!=_pin(expected_plan_sha256) or method.method_sha256!=_pin(expected_method_sha256):
        raise ValueError("Temporal plan or method digest differs from admission.")
    return plan,method


def _validate_fold_projection(release,plan):
    """Check exact existing membership; never create alternate fold rows."""
    receipt=release.dev_receipt
    frozen=set(release.frozen_search_indices)
    trains=[];validations=[];used=set();evaluated=set()
    for fold,commit,window in zip(release.folds,receipt.folds,plan.search_windows,strict=True):
        if (type(fold) is not TemporalFoldMaterialization or fold.fold_id!=commit.fold_id
                or window.fold_id!=commit.fold_id or window.train_cutoff!=commit.train_cutoff
                or window.validation_start!=commit.validation_start or window.validation_end!=commit.validation_end):
            raise ValueError("Temporal fold order or time windows differ from admission.")
        for raw,indices,pop in ((fold.training_csv,fold.training_indices,commit.training),
                                (fold.validation_csv,fold.validation_indices,commit.validation)):
            _check_population(raw,indices,pop,receipt.full_development.rows)
        train,valid=set(fold.training_indices),set(fold.validation_indices)
        if train&valid or evaluated&valid or not (train|valid)<=frozen:
            raise ValueError("Temporal fold membership is outside the admitted Search union.")
        used.update(train|valid);evaluated.update(valid);trains.append(train);validations.append(valid)
    if used!=frozen:
        raise ValueError("Frozen Search must be the exact union of admitted fold memberships.")

    # Independently check the original ordinal membership and exact serialized
    # bytes of every admitted fold against the Search union alone. Eligibility
    # assertions never assign, sample, move or add rows.
    fmt=plan.clock_format
    to_clock=lambda value:parse_temporal_clock(value,fmt)
    embargo=timedelta(days=plan.embargo_days)
    freeze=to_clock(plan.freeze_cutoff);freeze_label=freeze-embargo
    windows=[(to_clock(w.train_cutoff),to_clock(w.train_cutoff)-embargo,
              to_clock(w.validation_start),to_clock(w.validation_end)) for w in plan.search_windows]
    memberships=[frozen,*[indices for pair in zip(trains,validations,strict=True) for indices in pair]]
    hashers=[sha256() for _ in memberships]
    sizes=[0 for _ in memberships]
    grain_seen=set()
    try:
        with (io.TextIOWrapper(io.BytesIO(release.frozen_search_csv),encoding="utf-8-sig",newline="") as source,
              io.StringIO(newline="") as row_buffer):
            reader=csv.reader(source,strict=True);writer=csv.writer(row_buffer,lineterminator="\r\n")
            header=next(reader)
            required={plan.target_col,*plan.feature_cols,*plan.grain_columns,
                      plan.origin_col,plan.target_on_col,plan.label_available_on_col,*plan.feature_available_on.values()}
            if not required<=set(header):
                raise ValueError("Approved temporal physical columns are absent.")
            positions={name:header.index(name) for name in required}
            def encode(row):
                row_buffer.seek(0);row_buffer.truncate();writer.writerow(row)
                return row_buffer.getvalue().encode("utf-8")
            encoded=encode(header)
            for i,hasher in enumerate(hashers):
                hasher.update(encoded);sizes[i]=len(encoded)
            for ordinal,row in zip(release.frozen_search_indices,reader,strict=True):
                origin=to_clock(row[positions[plan.origin_col]])
                settled=to_clock(row[positions[plan.target_on_col]])
                published=to_clock(row[positions[plan.label_available_on_col]])
                if not origin<=settled<=published or not (origin<freeze and settled<freeze_label and published<freeze_label):
                    raise ValueError("Search contains an origin or label outside the frozen eligibility envelope.")
                if any(to_clock(row[positions[col]])>origin for col in set(plan.feature_available_on.values())):
                    raise ValueError("Search contains a feature unavailable at prediction origin.")
                if plan.grain_columns:
                    key=[row[positions[col]] for col in plan.grain_columns]
                    ident=sha256(canonical_json(key)).digest()
                    if any(not val.strip() for val in key) or ident in grain_seen:
                        raise ValueError("Search physical observation grain is incomplete or repeated.")
                    grain_seen.add(ident)
                for (cutoff,label_end,start,end),train,valid in zip(windows,trains,validations,strict=True):
                    # Check supplied membership equals registered eligibility
                    # *within the released Search union*, not an alternative.
                    if ((ordinal in train)!=(origin<cutoff and settled<label_end and published<label_end)
                            or (ordinal in valid)!=(start<=origin<end)):
                        raise ValueError("Supplied fold membership disagrees with registered temporal clocks.")
                encoded=encode(row)
                for i,indices in enumerate(memberships):
                    if ordinal in indices:
                        sizes[i]+=len(encoded);hashers[i].update(encoded)
    except (ValueError, csv.Error, UnicodeError, TypeError, KeyError, OverflowError):
        raise ValueError("Temporal Search projection could not be verified.") from None
    expected=[release.frozen_search_csv,*[raw for fold in release.folds for raw in (fold.training_csv,fold.validation_csv)]]
    if any(h.hexdigest()!=_sha(raw) or size!=len(raw) for h,size,raw in zip(hashers,sizes,expected,strict=True)):
        raise ValueError("Released fold bytes do not match the exact ordered Search projection.")


def validate_temporal_search_release(release, plan, method, *, expected_dev_receipt_sha256,
                                     expected_plan_sha256, expected_method_sha256, expected_authority_sha256):
    """Trusted app-only check; return fresh checked plan and method, no row data."""
    _pin(expected_authority_sha256)
    plan,method=_checked_plan_method(plan,method,expected_plan_sha256,expected_method_sha256)
    if type(release) is not TemporalSearchRelease or type(release.dev_receipt) is not TemporalDevReceipt:
        raise ValueError("Require an exact evaluator-released temporal Search-only bundle.")
    receipt=release.dev_receipt
    if (receipt.receipt_sha256!=_pin(expected_dev_receipt_sha256)
            or receipt.plan_sha256!=plan.plan_sha256 or receipt.clock!=TemporalClockBinding.from_plan(plan)
            or type(release.folds) is not tuple or len(release.folds)!=len(receipt.folds)
            or len(release.folds)!=len(plan.search_windows)):
        raise ValueError("Search-only release differs from its exact admitted receipt and plan.")
    _check_population(release.frozen_search_csv,release.frozen_search_indices,
                      receipt.frozen_search,receipt.full_development.rows)
    _validate_fold_projection(release,plan)
    return plan,method


@dataclass(frozen=True)
class TemporalModelSpec:
    estimator_id: str
    objective: str
    features: tuple[str,...]
    params: dict


def validate_temporal_model_experiment(experiment,allowed_features,target_col):
    return _validate_model_experiment(experiment,allowed_features,target_col,MODEL_OBJECTIVES)


def _validate_model_experiment(experiment,allowed_features,target_col,allowed_objectives):
    # Only trusted mode-specific code supplies this catalog. Never extend a mode
    # or derive its training loss by looking at a role-supplied metric/parameter.
    if (type(experiment) is not dict or set(experiment)!={"estimator_id","objective","feature_cols","params"}
            or type(experiment.get("estimator_id")) is not str
            or experiment["estimator_id"] not in allowed_objectives
            or type(experiment["objective"]) is not str
            or experiment["objective"] not in allowed_objectives[experiment["estimator_id"]]
            or type(experiment["feature_cols"]) is not list
            or not 1<=len(experiment["feature_cols"])<=MAX_FEATURES
            or any(type(name) is not str or not name for name in experiment["feature_cols"])
            or len(set(experiment["feature_cols"]))!=len(experiment["feature_cols"])
            or not set(experiment["feature_cols"])<=set(allowed_features) or target_col in experiment["feature_cols"]
            or type(experiment["params"]) is not dict):
        raise ValueError("Choose one supported temporal numeric estimator, loss and approved feature subset.")
    limits=parameter_limits("regression",experiment["estimator_id"],experiment["objective"])
    params=experiment["params"]
    if (set(params)-limits.keys() or any(type(value) not in limits[key][0]
            or not limits[key][1]<=value<=limits[key][2] or not math.isfinite(value)
            for key,value in params.items())):
        raise ValueError("Temporal estimator parameters exceed supported literal bounds.")
    return TemporalModelSpec(experiment["estimator_id"],experiment["objective"],tuple(experiment["feature_cols"]),dict(params))


def _action(raw,kind,plan,method,*,model_validator=validate_temporal_model_experiment):
    if type(raw) is not bytes or not 0<len(raw)<=MAX_ACTION_BYTES:
        raise ValueError("Provide a bounded explicit temporal Search action.")
    try:
        action=_llm_json.loads(raw)
    except (ValueError, UnicodeError):
        raise ValueError("Invalid temporal Search action JSON.") from None
    if type(action) is not dict or set(action)!={"action","experiment"} or type(action.get("action")) is not str:
        raise ValueError("Require an exact closed temporal Search action.")
    experiment=action["experiment"]
    if kind=="model":
        if action["action"] not in {"screen_candidate","submit_candidate"}:
            raise ValueError("Select exactly one model experiment.")
        spec=model_validator(experiment,plan.feature_cols,plan.target_col)
    else:
        if (action["action"]!="measure_baseline" or type(experiment) is not dict or set(experiment)!={"rule_id"}
                or type(experiment["rule_id"]) is not str or experiment["rule_id"] not in BASELINES
                or experiment["rule_id"]!=method.comparison_rule_id):
            raise ValueError("Select the exact admitted named temporal baseline.")
        spec=experiment["rule_id"]
    return action,experiment,spec


def read_temporal_xy(raw,feature_cols,target_col,rows):
    """Trusted app numeric projection of an admitted Search snapshot only."""
    if validate_csv_bounds(raw,max_header_chars=256)!=rows:
        raise ValueError("Temporal numeric rows differ from the admitted population.")
    X=np.empty((rows,len(feature_cols)),dtype=float);y=np.empty(rows,dtype=float)
    try:
        with io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig",newline="") as source:
            reader=csv.reader(source,strict=True);header=next(reader)
            positions=[header.index(name) for name in feature_cols];target=header.index(target_col)
            for i,row in enumerate(reader):
                y[i]=parse_temporal_numeric(row[target])
                for j,pos in enumerate(positions):
                    X[i,j]=parse_temporal_numeric(row[pos])
    except (ValueError, TypeError, OverflowError, csv.Error, UnicodeError):
        raise ValueError("Admitted temporal Search requires finite approved numeric values.") from None
    return X,y


def score_temporal_metric(metric_id,y,predictions):
    """Compute exact named MAE/RMSE; never choose a comparison or gate."""
    if metric_id not in METRICS:
        raise ValueError("Unsupported temporal evaluation metric.")
    try:
        y=np.asarray(y,dtype=float);pred=np.asarray(predictions,dtype=float)
        if (y.ndim!=1 or not 0<len(y)<=MAX_ROWS or y.shape!=pred.shape
                or not np.isfinite(y).all() or not np.isfinite(pred).all()):
            raise ValueError()
        with np.errstate(over="ignore",invalid="ignore"):
            residual=pred-y
            score=float(np.abs(residual).mean() if metric_id=="mae" else np.sqrt(np.square(residual).mean()))
        if not math.isfinite(score) or score<0:
            raise ValueError()
        return score
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Temporal metric is not finite for the admitted population.") from None


def temporal_baseline_value(rule_id,y):
    if rule_id not in BASELINES or np.ndim(y)!=1 or len(y)==0:
        raise ValueError("Unsupported or empty named temporal baseline.")
    prediction=float(np.mean(y) if rule_id=="constant_mean" else np.median(y))
    if not math.isfinite(prediction):
        raise ValueError("Temporal baseline state is not finite.")
    return prediction


def _measure(kind, action_json, release, plan, method, **pins):
    plan,method=validate_temporal_search_release(release,plan,method,**pins)
    action,experiment,spec=_action(action_json,kind,plan,method)
    receipt=release.dev_receipt;engine=temporal_engine_digest()
    scores=[]
    for fold,commit in zip(release.folds,receipt.folds,strict=True):
        features=spec.features if kind=="model" else ()
        X,y=read_temporal_xy(fold.training_csv,features,plan.target_col,commit.training.rows)
        Xv,yv=read_temporal_xy(fold.validation_csv,features,plan.target_col,commit.validation.rows)
        try:
            if kind=="model":
                model=make_standard_estimator(spec.estimator_id,task="regression",objective=spec.objective,
                                              seed=method.seed,params=spec.params)
                model.fit(X,y);pred=model.predict(Xv)  # no validation labels supplied to estimator
            else:
                pred=np.full(len(yv),temporal_baseline_value(spec,y),dtype=float)
            score=score_temporal_metric(method.metric_id,yv,pred)
        except Exception:
            raise ValueError("Temporal Search fit, inference or metric failed on its locked folds.") from None
        scores.append(TemporalFoldScore(fold.fold_id,commit.training.rows,commit.validation.rows,score))
    if temporal_engine_digest()!=engine:
        raise ValueError("Temporal numeric engine changed while Search was executing.")
    exp_hash=canonical_sha256(experiment)
    return TemporalMeasurementReceipt(kind,_selection_id(kind,plan.plan_sha256,method.method_sha256,
        receipt.receipt_sha256,exp_hash),canonical_json(experiment).decode(),exp_hash,canonical_sha256(action),
        receipt.full_development.csv_sha256,receipt.frozen_search.csv_sha256,receipt.frozen_search.membership_sha256,
        receipt.frozen_search.rows,plan.plan_sha256,receipt.descriptor_sha256,receipt.role_evidence_sha256,
        receipt.receipt_sha256,pins["expected_authority_sha256"],method.method_sha256,engine,method.metric_id,
        method.seed,tuple(scores),sum(item.score for item in scores)/len(scores),max(item.score for item in scores))


def measure_temporal_search(action_json:bytes,release:TemporalSearchRelease,plan:TemporalFinalSplitPlan,
                            method:TemporalResearchMethod,*,expected_dev_receipt_sha256:str,expected_plan_sha256:str,
                            expected_method_sha256:str,expected_authority_sha256:str) -> TemporalMeasurementReceipt:
    return _measure("model",action_json,release,plan,method,expected_dev_receipt_sha256=expected_dev_receipt_sha256,
        expected_plan_sha256=expected_plan_sha256,expected_method_sha256=expected_method_sha256,
        expected_authority_sha256=expected_authority_sha256)


def measure_temporal_baseline(action_json:bytes,release:TemporalSearchRelease,plan:TemporalFinalSplitPlan,
                              method:TemporalResearchMethod,*,expected_dev_receipt_sha256:str,expected_plan_sha256:str,
                              expected_method_sha256:str,expected_authority_sha256:str) -> TemporalMeasurementReceipt:
    return _measure("baseline",action_json,release,plan,method,expected_dev_receipt_sha256=expected_dev_receipt_sha256,
        expected_plan_sha256=expected_plan_sha256,expected_method_sha256=expected_method_sha256,
        expected_authority_sha256=expected_authority_sha256)
