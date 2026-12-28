"""Synthetic-only Stage 11: one explicit, app-executed paired Search measurement.

The host authenticates and spends a live child release before dispatch. Only
the exact projected Search view goes to the trusted numeric subprocess. That
process has no evaluator, source locator, Confirmation, Final or persistence
interface. Fold membership is a physical input, not a recipe to regenerate.
The fixture role sees only the app's bounded Stage-10 aggregate projection
and tool capabilities; no host commitments, outcomes or measured row data.
"""

import csv
from dataclasses import dataclass, replace
import io
import math
import multiprocessing
from threading import Event, Thread
from uuid import uuid4

import pandas as pd
from threadpoolctl import threadpool_limits

from . import _llm_json
from ._artifact_io import json_bytes, sha256
from .model_lab import declarative_dev as dev
from .model_lab.declarative_experiment_space import ESTIMATORS, experiment_schema, loss_parameter_limits
from .model_lab._referee_data import Fold
from .model_lab._referee_metrics import score_objective, validate_objective
from .model_lab.declarative_equivalence_nested import validate_equivalence_search_view
from .model_lab.declarative_equivalence_plan import describe_equivalence_feature_scope
from .model_lab.declarative_equivalence_search_view import build_equivalence_search_profile
from .model_lab.declarative_feature_transform import TRANSFORM_VERSION, _numeric_lexeme


class EquivalenceFixtureSearchError(ValueError):
    """Fixed technical reason; never publish raw cell values or exception text."""


def _need(ok, code):
    if not ok:
        raise EquivalenceFixtureSearchError(code)


_INVALID = 'equivalence_search_invalid_choice'
_FAILED = 'equivalence_search_measurement_failed'
_IDS = ESTIMATORS


@dataclass(frozen=True, slots=True, repr=False)
class EquivalenceFixtureSearchResult:
    status: str
    evidence_sha256: str  # private content identity, not a model/authority
    _summary: bytes

    def public_summary(self):
        return _llm_json.loads(self._summary)


@dataclass(frozen=True, slots=True, repr=False)
class _FitScope:
    """Only the interface consumed by the stock spec/fit functions; not an assessment recipe."""
    task: str
    target_col: str
    feature_cols: tuple
    column_types: dict
    seed: int
    classes: tuple = ()
    row_id_col = group_col = duplicate_unit_col = None
    auxiliary_target_cols = ()
    time_columns = frozenset()


def _schema(task, *, numeric_only=False):
    def obj(properties):
        return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)

    exp = experiment_schema(task, numeric_only=numeric_only)
    measures = dict(action={'const':'measure'}, metric_id={'enum':sorted(dev._SUPPORTED_METRICS[task])},
                    rule_id={'enum':list(dev.baseline_rule_ids(task))},
                    seed={'type':'integer','minimum':0,'maximum':2**32-1}, experiment=exp)
    return {'oneOf':[obj(measures), obj({k:({'const':'defer'} if k=='action' else {'type':'null'}) for k in measures})]}


def _request(profile, n_folds, scope):
    task = profile['task']
    caps = {
        'supported_estimators': list(_IDS), 'supported_metrics':sorted(dev._SUPPORTED_METRICS[task]),
        'baseline_rule_ids':list(dev.baseline_rule_ids(task)), 'n_folds':n_folds,
        'fold_policy':'Exact precommitted tuple-group folds. Equal-weight mean of fold scores; no ranking.',
        'feature_policy':('Select only documented physical inputs and one explicit numeric or one-hot policy for '
                          'each. Subsets/encodings may collapse distinct full tuples. No hidden group input.'),
        'target_policy':('Regression: bounded finite decimals. Classification: exact nonblank CSV strings; '
                         '2 binary or 3 to 16 multiclass labels, each present in every training fold. '
                         'Probability order is lexical. No inference from Confirmation or Final.'),
        'parameter_limits_by_estimator_and_objective':loss_parameter_limits(task),
        'params_policy':'An explicit empty params object requests factory constants.',
        'max_candidate_action_bytes': dev.MAX_ACTION_BYTES,
        'fixture_only': True, 'retention':False, 'official_evaluation':False,
    }
    packet = dict(role='model_designer', schema_name='EquivalenceFixtureSearchTurn',
                  relay_scope='equivalence_fixture_search_only', request_id=uuid4().hex,
                  model=scope.model, effort=scope.effort, context={'search_profile':profile,'capabilities':caps},
                  schema=_schema(task))
    return {**packet,'request_sha256':sha256(json_bytes(packet))}


def _receive(planning, exchange, packet):
    limit = planning.scope.max_response_bytes
    done, results = Event(), []
    outgoing = json_bytes(packet)

    def cancelled():
        try:
            planning.check_live()
            return False
        except ValueError:
            return True

    def invoke():
        try:
            planning.check_live()
            value = exchange(outgoing, timeout=planning.remaining_seconds, max_response_bytes=limit, cancelled=cancelled)
            if type(value) is bytes and 0 < len(value) <= 6*limit+4096:
                results.append(value)
        except Exception:
            pass
        finally:
            done.set()

    Thread(target=invoke, daemon=True, name='synthetic-equivalence-search-exchange').start()
    while not done.wait(min(.05, planning.remaining_seconds)):
        planning.check_live()
    planning.check_live()
    _need(len(results) == 1, 'equivalence_search_exchange_failed')
    try:
        reply = _llm_json.loads(results[0])
        _need(type(reply) is dict and set(reply)=={'request_id','request_sha256','raw_response'}
              and reply['request_id']==packet['request_id'] and reply['request_sha256']==packet['request_sha256']
              and type(reply['raw_response']) is str and 0 < len(reply['raw_response'].encode()) <= limit,
              'equivalence_search_reply_mismatch')
        return _llm_json.loads(reply['raw_response']), sha256(results[0])
    except EquivalenceFixtureSearchError:
        raise
    except (ValueError, UnicodeError, TypeError):
        raise EquivalenceFixtureSearchError(_INVALID) from None


def _choice(raw, profile):
    _need(type(raw) is dict and set(raw)=={'action','metric_id','rule_id','seed','experiment'}, _INVALID)
    if raw['action'] == 'defer':
        _need(all(v is None for k,v in raw.items() if k!='action'), _INVALID)
        return None
    try:
        task, exp = profile['task'], raw['experiment']
        _need(raw['action']=='measure' and type(raw['seed']) is int and 0 <= raw['seed'] < 2**32
              and type(exp) is dict and set(exp)=={'estimator_id','objective','params','feature_cols','preprocessing'}
              and raw['metric_id'] in dev._SUPPORTED_METRICS[task] and raw['rule_id'] in dev.baseline_rule_ids(task),
              _INVALID)
        types = {col['name']:col['documented_type'] for col in profile['approved_inputs']}
        scope = _FitScope(task, profile['target_col'], tuple(types), types, raw['seed'])
        spec = dev._spec(json_bytes(dict(action='submit_candidate',experiment=exp)), scope,
                         feature_transform_version=TRANSFORM_VERSION)
        return scope, spec, validate_objective(task, {'metric_id':raw['metric_id']}), raw['rule_id']
    except (KeyError, ValueError, TypeError, OverflowError, UnicodeError):
        raise EquivalenceFixtureSearchError(_INVALID) from None


class CandidateTrialFailure(ValueError):
    """Only closed recipe-local failure categories may be sent to the v2 role."""
    codes = ("candidate_fit_or_transform_failed", "candidate_metric_failed")

    def __init__(self, code):
        if code not in self.codes:
            raise ValueError("equivalence_search_invalid_failure")
        self.code = code
        super().__init__(code)


def _measure_view(view, projection_pin, scope, spec, objective, rule_id, *, candidate_failures=False):
    """Child only. No legacy DEV preparation, split generators or storage paths."""
    validate_equivalence_search_view(view, expected_projection_sha256=projection_pin)
    lexical, labels = {}, []
    with io.TextIOWrapper(io.BytesIO(view.search_csv), encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        target_pos, feature_pos = header.index(scope.target_col), [header.index(k) for k in spec.features]
        for pos, row in enumerate(reader):
            lexical[pos] = tuple(row[i] for i in feature_pos)
            target = row[target_pos]
            if scope.task=='regression':
                target = _numeric_lexeme(target)
            else:
                _need(target.strip(), _FAILED)
            labels.append(target)
    # No unselected fields in the numeric frames. Fold indices remain the exact
    # zero-based logical records of the authenticated Search bytes.
    frame = pd.DataFrame({scope.target_col:labels})
    if scope.task!='regression':
        classes = tuple(sorted({labels[i] for i in view.folds[0].train_indices}))
        _need((len(classes)==2 if scope.task=='binary' else 3 <= len(classes) <= dev.MAX_CLASSES), _FAILED)
        scope = replace(scope, classes=classes)
    scores = [[], []]
    for locked in view.folds:
        train = frame.iloc[list(locked.train_indices)]
        truth = frame.iloc[list(locked.validation_indices)]
        unseen = truth.iloc[:, :0]  # indices only; no validation outcomes in either predict call
        pred_ref = dev._predict_baseline(rule_id, scope, Fold(locked.fold_id, train, unseen))
        # Broken population, comparator or locked metric is a terminal
        # failure, never a candidate the role can revise away.
        bval = score_objective(scope.task, objective, truth[scope.target_col], pred_ref, classes=scope.classes)
        _need(type(bval) in (int, float) and math.isfinite(bval), _FAILED)
        try:
            pred_model = dev._fit_predict(spec, scope, train, unseen, lexical_rows=lexical)
        except (ValueError, ArithmeticError):
            if candidate_failures:
                raise CandidateTrialFailure("candidate_fit_or_transform_failed") from None
            raise
        try:
            value = score_objective(scope.task, objective, truth[scope.target_col], pred_model, classes=scope.classes)
            _need(type(value) in (int, float) and math.isfinite(value), _FAILED)
        except (ValueError, ArithmeticError):
            if candidate_failures:
                raise CandidateTrialFailure("candidate_metric_failed") from None
            raise
        scores[0].append(float(bval))
        scores[1].append(float(value))
    return {'baseline_mean_score':sum(scores[0])/len(scores[0]), 'candidate_mean_score':sum(scores[1])/len(scores[1]),
            'fold_count':len(view.folds),'search_rows':len(frame)}


def _child(pipe, args, candidate_failures=False):
    try:
        from .model_lab.app_evaluator_process import _harden_child
        _harden_child()
        with threadpool_limits(limits=1):
            result = _measure_view(*args, candidate_failures=candidate_failures)
        pipe.send_bytes(json_bytes(result))
    except CandidateTrialFailure as exc:
        pipe.send_bytes(json_bytes({"rejected": exc.code}) if candidate_failures else b'null')
    except Exception:
        pipe.send_bytes(b'null')  # no partial scores / training data-bearing errors
    finally:
        pipe.close()


def _measure(planning, *args, candidate_failures=False):
    ctx = multiprocessing.get_context('spawn')
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_child, args=(writer,args,candidate_failures), daemon=True)
    try:
        planning.check_live()
        child.start()
        writer.close()
        while not reader.poll(min(.05, planning.remaining_seconds)):
            planning.check_live()
            _need(child.is_alive() or reader.poll(0), _FAILED)
        record = _llm_json.loads(reader.recv_bytes(2048))
        planning.check_live()
        if candidate_failures and type(record) is dict and set(record) == {"rejected"}:
            raise CandidateTrialFailure(record["rejected"])
        _need(type(record) is dict and set(record) == {'baseline_mean_score','candidate_mean_score','fold_count','search_rows'}
              and all(type(record[k]) is float and math.isfinite(record[k]) for k in ('baseline_mean_score','candidate_mean_score'))
              and all(type(record[k]) is int for k in ('fold_count','search_rows')), _FAILED)
        return record
    except (OSError, EOFError, RuntimeError):
        raise EquivalenceFixtureSearchError(_FAILED) from None
    finally:
        reader.close()
        writer.close()
        if child.pid is not None:
            child.join(.05)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def run_equivalence_fixture_search(*, host_session, planning_session, evaluator_session, authority, release, exchange):
    """Exactly one synthetic role/execution; no user-provided body or trusted pin arguments."""
    from .broker.equivalence_fixture_planning_transport import EquivalenceFixturePlanningSession
    from .equivalence_fixture_authority import EquivalenceFixtureHostSession
    _need(type(host_session) is EquivalenceFixtureHostSession and type(planning_session) is EquivalenceFixturePlanningSession
          and host_session.planning_session is planning_session and callable(exchange), 'equivalence_search_wrong_session')
    verify = {'evaluator_session':evaluator_session, 'release':release}
    view = host_session.claim_worker(authority, **verify)
    binding = planning_session.require_verified_binding(authority.binding_sha256)
    profile = build_equivalence_search_profile(
        publisher_descriptor=binding.publisher_descriptor, descriptor=binding.descriptor, plan=binding.outer_plan,
        search_view=view, source_binding_sha256=binding.scope.source_binding_sha256,
        expected_descriptor_sha256=binding.scope.descriptor_sha256, expected_plan_sha256=binding.outer_plan.plan_sha256,
        expected_inner_plan_sha256=binding.inner_plan.plan_sha256, expected_projection_sha256=authority.search_projection_sha256)
    packet = _request(profile, len(view.folds), binding.scope)
    host_session.verify(authority, **verify)
    planning_session.charge_worker_call(authority.binding_sha256)
    raw, response_pin = _receive(planning_session, exchange, packet)
    chosen = _choice(raw, profile)
    summary = dict(status='fixture_research_deferred', fixture_only=True, split_claim=profile['split_claim'],
                   official_evaluation=False, provider_verified=False, usage_accounting='unknown', saved_model=False)
    host_session.verify(authority, **verify)
    if chosen is not None:
        scope, spec, objective, rule = chosen
        describe_equivalence_feature_scope(binding.outer_plan, spec.features, expected_plan_sha256=view.outer_plan_sha256)
        measured = _measure(planning_session, view, authority.search_projection_sha256, scope, spec, objective, rule)
        _need(measured['fold_count']==len(view.folds) and measured['search_rows']==profile['row_count'], _FAILED)
        summary.update(status='fixture_search_measured', estimator_id=spec.estimator_id, training_objective=spec.objective,
                       rule_id=rule, metric_id=objective.metric_id, **measured)
    host_session.verify(authority, **verify)
    digest = sha256(json_bytes({'schema_version':'equivalence-fixture-search-evidence.v1','authority':authority.authority_sha256,
                                'request':packet['request_sha256'],'response':response_pin,'measurement':summary}))
    return EquivalenceFixtureSearchResult(summary['status'],digest,json_bytes(summary))
