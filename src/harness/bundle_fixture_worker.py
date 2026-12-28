"""Synthetic-only app bridge from a live, verified DEV release to one Search action.

Callers supply an already approved, compiled inner contract, not arbitrary recipes to
try repeatedly. The researcher sees metadata and chooses an exact experiment and
per-feature preprocessing, or defers. The trusted stock tool partitions the original
DEV before inference, fitting and scoring; no full-DEV EDA is performed. This stage
is not consultation, a saved model, a native assessment, a real provider, or a
Confirmation/final/publication grant. No path, lookup table or ledger is a role input.
"""
from dataclasses import dataclass
import math
import multiprocessing
from threading import Event, Thread
from uuid import uuid4

from . import _llm_json
from ._artifact_io import json_bytes, sha256
from .contracts.common import canonical_sha256
from .model_lab import declarative_dev as dev
from .model_lab.declarative_experiment_space import ESTIMATORS, experiment_schema, loss_parameter_limits
from .model_lab._referee_data import parse_recipe
from .model_lab.declarative_bundle_bridge import validate_bundle_inner_recipe
from .model_lab.declarative_bundle_plan import validate_bundle_feature_selection
from .model_lab.declarative_feature_transform import TRANSFORM_VERSION
from .model_lab.design_package import ValidatedDesignPackage, ExecutionContract
from .model_lab.orchestration.schema import (declarative_assessment_search_schema,
                                               decode_declarative_assessment_search_turn)


class BundleFixtureSearchError(ValueError):
    """Fixed technical categories only. Never return cell, path or rejected role text."""


def _need(ok, code):
    if not ok:
        raise BundleFixtureSearchError(code)


@dataclass(frozen=True, repr=False)
class BundleFixtureSearchResult:
    status: str
    evidence_sha256: str  # private, non-authoritative content pin, never in a role packet
    _summary: bytes

    def public_summary(self):
        return _llm_json.loads(self._summary)


def _scope_clock_lock(binding, package, contract):
    # Synthetic route carries the already chosen wording literally; this is not
    # a semantic similarity test or retroactive change to native legacy scopes.
    outer = binding.outer_plan
    locked = {'decision_time':outer.decision_time, 'prediction_horizon':outer.prediction_horizon}
    terms = package.decision_terms
    handoff = package.agreement.get('handoff')
    declarations = [package.agreement, terms]
    if isinstance(handoff, dict):
        declarations.append(handoff)
    declarations += [d['decision_terms'] for d in tuple(declarations) if isinstance(d.get('decision_terms'),dict)]
    _need(contract.decision_time==package.decision_time==outer.decision_time
          and all(terms.get(k)==v for k,v in locked.items())
          and all(d[k]==v for d in declarations for k,v in locked.items() if k in d),
          'bundle_search_changed_observation_scope')


def _request(binding, contract, recipe):
    schema = declarative_assessment_search_schema(feature_transform_version=TRANSFORM_VERSION)
    schema['properties']['action'] = {'type':'string', 'enum':['submit_candidate','needs_enrichment'],
        'description':'Measure one explicit synthetic Search candidate or defer. No assessment action.'}
    schema['properties']['recommended_bundle_id'] = {'type':'null'}
    schema['properties']['reason']['description'] = 'Required only to explain a deferral.'
    schema['properties']['experiment']['description'] = (
        'For submit_candidate encode the estimator_id, objective, feature_cols, params and preprocessing '
        '(version and features) as one JSON string. Use explicit policies for exactly the selected '
        'columns. An empty params map requests factory constants. No paths, code, batches or inference '
        'of a missing policy. Use null when deferring.')
    names = tuple(contract.feature_cols)
    types = {c.name:c.data_type for c in binding.derived_descriptor.columns}
    _need(all(types.get(c) == recipe.column_types.get(c) for c in names), 'bundle_search_column_type')
    # The legacy bundle protocol encodes experiment as JSON inside a string.
    # Describe the same closed inner schema, then enforce its constraints with
    # the decoder and task-specific _spec before sending any bytes to a fit.
    inner = experiment_schema(recipe.task)
    for variant in inner['oneOf']:
        variant['properties'].update(task={'const':recipe.task}, target_col={'const':recipe.target_col})
    schema['properties']['experiment'].update(contentMediaType='application/json', contentSchema=inner)
    context = {'task':recipe.task, 'target_col':recipe.target_col,
        'feature_columns':[{'name':name,'data_type':types[name]} for name in names],
        'metric_id':dev._dev_objective(recipe).metric_id, 'split_mode':recipe.split_mode, 'n_splits':recipe.n_splits,
        'feature_transform_version':TRANSFORM_VERSION, 'supported_estimators':list(ESTIMATORS),
        'parameter_limits_by_estimator_and_objective':loss_parameter_limits(recipe.task),
        'preprocessing_policies':{'numeric':{'missing_tokens':'explicit list', 'impute':['reject','median','constant'],
            'constant':'finite number for constant; null otherwise'}, 'one_hot':{'missing_tokens':'explicit list',
            'missing':['reject','bucket'], 'unknown':['reject','all_zero']}}}
    packet = dict(role='model_designer', schema_name='BundleFixtureSearchTurn', relay_scope='bundle_fixture_search_only',
        model=binding.scope.model, effort=binding.scope.effort, request_id=uuid4().hex, context=context, schema=schema)
    return {**packet, 'request_sha256':canonical_sha256(packet)}


def _receive(planning, exchange, packet, limit):
    """Only the injected trusted fixture responder runs here, never a real provider/mailbox."""
    wire = json_bytes(packet)
    done, result = Event(), []
    def cancelled():
        try:
            planning.check_live()
            return False
        except ValueError:
            return True
    def invoke():
        try:
            planning.check_live()
            answer = exchange(wire, timeout=planning.remaining_seconds, max_response_bytes=limit, cancelled=cancelled)
            if type(answer) is bytes and 0 < len(answer) <= 6*limit+4096:
                result.append(answer)
        except Exception:
            pass
        finally:
            done.set()
    Thread(target=invoke, daemon=True, name='synthetic-bundle-research-exchange').start()
    while not done.wait(min(.05, planning.remaining_seconds)):
        planning.check_live()
    planning.check_live()
    _need(len(result)==1,'bundle_search_exchange_failed')
    enc = result[0]
    try:
        reply = _llm_json.loads(enc)
        _need(type(reply) is dict and set(reply)=={'request_id','request_sha256','raw_response'}
              and reply['request_id']==packet['request_id'] and reply['request_sha256']==packet['request_sha256']
              and type(reply['raw_response']) is str and 0 < len(reply['raw_response'].encode()) <= limit,
              'bundle_search_reply_mismatch')
        raw = _llm_json.loads(reply['raw_response'])
        _need(type(raw) is dict and set(raw)==set(packet['schema']['required']) and raw.get('action')
              in ('submit_candidate','needs_enrichment') and raw['recommended_bundle_id'] is None
              and (raw['experiment'] is None or type(raw['experiment']) is str), 'bundle_search_invalid_choice')
        return raw, sha256(enc)
    except BundleFixtureSearchError:
        raise
    except (ValueError, KeyError, TypeError, UnicodeError, OverflowError):
        raise BundleFixtureSearchError('bundle_search_invalid_choice') from None


def _measure_child(sender, data, recipe_json, chosen):
    # A spawned trusted app tool, no source/manifest, no evaluator/key, no executable candidate,
    # no arbitrary target or pickled result. Only the stock inner Search mask can feed fitting.
    try:
        from .model_lab.app_evaluator_process import _harden_child
        _harden_child()
        recipe = parse_recipe(_llm_json.loads(recipe_json))
        measured = dev.measure_declarative_dev(chosen, data, recipe, feature_transform_version=TRANSFORM_VERSION)
        sender.send_bytes(json_bytes(measured))
    except Exception:
        sender.send_bytes(b'null')
    finally:
        sender.close()


def _measure(planning, data, recipe_json, chosen):
    ctx = multiprocessing.get_context('spawn')
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_measure_child, args=(writer, data, recipe_json, chosen), daemon=True)
    try:
        planning.check_live()
        child.start()
        writer.close()
        while not reader.poll(min(.05, planning.remaining_seconds)):
            planning.check_live()
            _need(child.is_alive() or reader.poll(0), 'bundle_search_measurement_failed')
        raw = reader.recv_bytes(8192)
        planning.check_live()
        record = _llm_json.loads(raw)
        _need(type(record) is dict, 'bundle_search_measurement_failed')
        return record
    except (OSError, EOFError, RuntimeError):
        raise BundleFixtureSearchError('bundle_search_measurement_failed') from None
    finally:
        reader.close()
        writer.close()
        if child.pid is not None:
            child.join(.05)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def run_bundle_fixture_search(*, host_session, planning_session, evaluator_session, authority, release,
                              package, contract, recipe_document, exchange):
    from .broker.bundle_fixture_planning_transport import BundleFixturePlanningSession
    from .bundle_fixture_authority import BundleFixtureHostSession
    _need(type(host_session) is BundleFixtureHostSession and type(planning_session) is BundleFixturePlanningSession
          and host_session.planning_session is planning_session and callable(exchange), 'bundle_search_wrong_session')
    host_session.claim_worker(authority, evaluator_session=evaluator_session, release=release)
    # No trust in an authority object, caller-provided digest or copied DEV release alone.
    binding = planning_session.require_verified_binding(authority.binding_sha256)
    try:
        _need(type(contract) is ExecutionContract and type(package) is ValidatedDesignPackage
              and type(recipe_document) is dict, 'bundle_search_invalid_recipe')
        package = ValidatedDesignPackage.model_validate(package.model_dump(mode='json'))
        contract = ExecutionContract.model_validate(contract.model_dump(mode='json'))
        recipe_wire = json_bytes(recipe_document)
        _need(0 < len(recipe_wire)<=256*1024, 'bundle_search_invalid_recipe')
        doc = _llm_json.loads(recipe_wire)
        validate_bundle_inner_recipe(binding, expected_binding_sha256=authority.binding_sha256,
            source=planning_session.source, package=package, contract=contract, recipe_document=doc)
        _scope_clock_lock(binding, package, contract)
        catalog = [t for t in package.ontology['inventory'] if t['table_id']==binding.derived_descriptor.table_id]
        _need(len(catalog)==1 and catalog[0].get('sha256')==authority.development_sha256
              and type(catalog[0].get('rows')) is int and catalog[0]['rows']==release.development_rows
              and contract.holdout_sha256==release.holdout_sha256==authority.holdout_sha256
              and contract.holdout_identity_sha256 in (None,authority.holdout_sha256)
              and contract.objective_spec is not None and contract.final_fit_scope in ('search_only','development_excluding_confirmation')
              and contract.release_error_examples is not True and contract.release_regression_holdout_rows is not True,
              'bundle_search_recipe_binding')
        recipe = parse_recipe(doc)
        packet = _request(binding, contract, recipe)
    except BundleFixtureSearchError:
        raise
    except (TypeError, ValueError, KeyError, IndexError, UnicodeError, OverflowError, RecursionError):
        raise BundleFixtureSearchError('bundle_search_invalid_recipe') from None
    recipe_pin = sha256(recipe_wire)
    host_session.lock_search_once(authority, evaluator_session=evaluator_session, release=release, recipe_sha256=recipe_pin)
    planning_session.charge_worker_call(authority.binding_sha256)
    raw, wire_pin = _receive(planning_session, exchange, packet, binding.scope.max_response_bytes)
    try:
        choice = decode_declarative_assessment_search_turn(raw, feature_transform_version=TRANSFORM_VERSION,
                                                            column_types=recipe.column_types)
        action = choice['action']
        if action=='submit_candidate':
            exp = choice['experiment']
            validate_bundle_feature_selection(binding.descriptor, binding.join_plan, exp['feature_cols'],
                                              expected_prebody_sha256=binding.request.prebody_sha256)
            chosen = json_bytes({'action':action,'experiment':exp})
            dev._spec(chosen, recipe, feature_transform_version=TRANSFORM_VERSION)  # inspect before body processing
    except (TypeError, ValueError, KeyError, UnicodeError, OverflowError):
        raise BundleFixtureSearchError('bundle_search_invalid_choice') from None
    host_session.verify(authority, evaluator_session=evaluator_session, release=release)
    summary = {'status':'fixture_research_deferred','fixture_only':True,'official_evaluation':False,
        'provider_verified':False,'usage_accounting':'unknown','saved_model':False}
    evidence = {'schema_version':'bundle-fixture-search-measurement.v1','host':authority.authority_sha256,
        'request':packet['request_sha256'],'response':wire_pin,'recipe':recipe_pin}
    if action=='submit_candidate':
        rec = _measure(planning_session, release.development_csv, recipe_wire, chosen)
        _need(rec.get('status')=='DEV_SEARCH_MEASURED' and rec.get('official_evaluation') is False
              and rec.get('execution_kind')=='trusted_declarative_dev' and rec.get('feature_transform_version')==TRANSFORM_VERSION
              and rec.get('preprocessing_sha256')==canonical_sha256(exp['preprocessing'])
              and rec.get('estimator_id')==exp['estimator_id'] and rec.get('training_objective')==exp['objective']
              and rec.get('metric_id')==packet['context']['metric_id'] and type(rec.get('mean_score')) is float
              and math.isfinite(rec['mean_score']) and type(rec.get('search_rows')) is int and rec['search_rows']>0
              and type(rec.get('fold_count')) is int and rec['fold_count']==recipe.n_splits, 'bundle_search_measurement_failed')
        summary.update(status='fixture_search_measured', **{key:rec[key] for key in
                       ('estimator_id','training_objective','metric_id','fold_count','search_rows','mean_score')})
        evidence.update(action=sha256(chosen), measurement=canonical_sha256(rec))
    host_session.verify(authority, evaluator_session=evaluator_session, release=release)
    return BundleFixtureSearchResult(summary['status'], canonical_sha256(evidence), json_bytes(summary))
