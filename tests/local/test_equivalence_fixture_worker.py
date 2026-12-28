"""Invented labels/groups only. These checks are not provider or official results."""
from copy import deepcopy
import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
from types import SimpleNamespace

import pytest

from harness import equivalence_fixture_worker as w
from harness.model_lab.declarative_combined_plan import CombinedPublisherDescriptor
from harness.model_lab.declarative_equivalence_nested import EquivalenceInnerPlan, build_nested_equivalence_partitions
from harness.model_lab.declarative_equivalence_partition import derive_equivalence_partitions
from harness.model_lab.declarative_equivalence_plan import EquivalenceDescriptor, EquivalencePlan
from harness.model_lab.declarative_equivalence_search_view import build_equivalence_search_profile
from harness.model_lab.declarative_feature_transform import TRANSFORM_VERSION


def fixture(task='regression', missing_class=False):
    pub = CombinedPublisherDescriptor(schema_version="combined-publisher-descriptor.v2", table_id="input",
        columns=[dict(name=k, data_type=t, role=r, unit=None) for k,t,r in (
            ('x','number','input'),('shade','categorical','input'),('y','number' if task=='regression' else 'categorical','outcome'),
            ('identity','text','key'),('forbidden','text','metadata'))],
        documented_grain_keys=[['identity']], documented_group_keys=[], observation_description=None,
        documented_independence_basis={"kind":"unknown","description":None})
    desc = EquivalenceDescriptor(schema_version='equivalence-descriptor.v1', publisher_descriptor_sha256=pub.descriptor_sha256,
        source_binding_sha256='a'*64, approved_predictor_cols=['x','shade'], comparison='exact_csv_lexical',
        scope='unseen_full_predictor_tuples_only')
    args = dict(publisher_descriptor=pub, descriptor=desc,source_binding_sha256='a'*64,
                expected_descriptor_sha256=desc.descriptor_sha256)
    plan = EquivalencePlan(schema_version='equivalence-plan.v1', descriptor_sha256=desc.descriptor_sha256,
        task=task, target_col='y', tuple_cols=['x','shade'], fraction_numerator=1,fraction_denominator=5,
        seed=47,conflict_policy='retain_all_rows')
    inner = EquivalenceInnerPlan('equivalence-inner-plan.v1',plan.plan_sha256,1,4,10,3,21)
    buf = io.StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(['x','shade','y','identity','forbidden'])
    for i in range(120):
        for copy in range(2):
            y = (i*3+2) if task=='regression' else 'outcome-secret-'+str((i+copy)%(2 if task=='binary' else 3))
            writer.writerow([i, 'class-lexeme-'+str(i%3), y if not missing_class else 'ONE',
                             'identity-secret-'+str(i)+str(copy), 'hidden\nnotes'])
    data = buf.getvalue().encode()
    outer = derive_equivalence_partitions(data, plan, **args, expected_source_sha256=sha256(data).hexdigest(),
        expected_plan_sha256=plan.plan_sha256, role_evidence_sha256='b'*64)
    nested = build_nested_equivalence_partitions(outer.development_csv, inner, outer_derivation=outer.derivation,
        outer_sidecar=outer.sidecar, expected_outer_derivation_sha256=outer.derivation.derivation_sha256,
        expected_inner_plan_sha256=inner.plan_sha256,inner_role_evidence_sha256='c'*64)
    view = nested.search_view
    return view, nested.receipt.search_projection_sha256, build_equivalence_search_profile(**args, plan=plan, search_view=view,
        expected_plan_sha256=plan.plan_sha256, expected_inner_plan_sha256=inner.plan_sha256,
        expected_projection_sha256=nested.receipt.search_projection_sha256)


def choice(task='regression', estimator='linear_regularized', metric=None, rule=None, **overrides):
    return dict(action='measure', seed=38, metric_id=metric or ('mae' if task=='regression' else 'log_loss'),
        rule_id=rule or ('constant_mean' if task=='regression' else 'class_prior'),
        experiment=dict(estimator_id=estimator, objective='mse' if task=='regression' else 'logloss',
            feature_cols=['x','shade'], params={'max_iter':5} if estimator=='hist_gbdt' else {},
            preprocessing={'version':TRANSFORM_VERSION,'features':{
                'x':{'kind':'numeric','missing_tokens':[],'impute':'reject','constant':None},
                'shade':{'kind':'one_hot','missing_tokens':[],'missing':'reject','unknown':'all_zero'}}}),
        **overrides)


def test_exact_pinned_rows_both_methods_no_resplit_or_synthetic_feature(monkeypatch):
    view, pin, profile = fixture()
    scope, spec, obj, rule = w._choice(choice(),profile)
    def forbid(*args, **kwargs):
        pytest.fail("legacy DEV split/fit must never receive this Search view")
    for name in ('_search_layout','_development_search','make_folds','prepare_frame','measure_declarative_dev'):
        monkeypatch.setattr(w.dev, name, forbid)
    seen = []
    run, predict = w.dev._fit_predict, w.dev._predict_baseline
    def tracked(spec, recipe, train, validation, *, lexical_rows):
        seen.append(('candidate',tuple(train.index),tuple(validation.index)))
        assert list(train.columns)==['y'] and list(validation.columns)==[] and spec.features==('x','shade')
        assert all(len(mark)==2 for mark in lexical_rows.values())  # neither auxiliary field/group ID nor y
        return run(spec, recipe, train, validation, lexical_rows=lexical_rows)
    def tracked_baseline(rule_id, scope, fold):
        seen.append(('baseline',tuple(fold.train.index),tuple(fold.evaluation.index)))
        assert list(fold.evaluation.columns)==[] and list(fold.train.columns)==['y']
        return predict(rule_id, scope, fold)
    monkeypatch.setattr(w.dev,'_fit_predict',tracked)
    monkeypatch.setattr(w.dev,'_predict_baseline',tracked_baseline)
    measured = w._measure_view(view,pin,scope,spec,obj,rule)
    assert seen==[(kind,fold.train_indices,fold.validation_indices) for fold in view.folds
                  for kind in ('baseline','candidate')]
    assert measured['search_rows']==profile['row_count'] and measured['fold_count']==3
    rows = list(csv.DictReader(io.StringIO(view.search_csv.decode(),newline='')))
    costs = []
    for f in view.folds:
        mean = sum(float(rows[i]['y']) for i in f.train_indices)/len(f.train_indices)
        costs.append(sum(abs(float(rows[i]['y'])-mean) for i in f.validation_indices)/len(f.validation_indices))
        assert {rows[i]['x'] for i in f.train_indices}.isdisjoint({rows[i]['x'] for i in f.validation_indices})
    assert measured['baseline_mean_score']==pytest.approx(sum(costs)/len(costs))
    assert measured['candidate_mean_score'] < .05


@pytest.mark.parametrize("task,metric,rule,estimator",[
    ('regression','rmse','constant_median','hist_gbdt'),
    ('binary','brier','class_prior','linear_regularized'),
    ('binary','log_loss','majority_class','hist_gbdt'),
    ('multiclass','accuracy','class_prior','linear_regularized'),
    ('multiclass','balanced_accuracy','majority_class','hist_gbdt'),
    ('multiclass','macro_f1','class_prior','linear_regularized'),
    ('multiclass','log_loss','class_prior','hist_gbdt')])
def test_fixed_experiments_produce_only_two_aggregate_values(task, metric, rule, estimator):
    view,pin,profile = fixture(task)
    chosen = w._choice(choice(task,estimator,metric,rule),profile)
    with w.threadpool_limits(limits=1):
        rec = w._measure_view(view,pin,*chosen)
    assert set(rec)=={'baseline_mean_score','candidate_mean_score','search_rows','fold_count'}
    assert all(w.math.isfinite(v) for v in rec.values())
    assert rec['fold_count']==len(view.folds) and rec['search_rows']==profile['row_count']


def test_public_role_packet_is_aggregate_projection_only():
    view,pin,profile = fixture('binary')
    packet = w._request(profile,len(view.folds),SimpleNamespace(model='fixture-model',effort='high'))
    assert set(packet['context'])=={'search_profile','capabilities'}
    assert packet['context']['search_profile']==profile
    raw = json.dumps(packet)
    for marker in ('outcome-secret','class-lexeme-','identity-secret-','hidden\\nnotes','forbidden',pin,'a'*64,'b'*64,'c'*64,
                   'validation_indices','search_csv'):
        assert marker not in raw
    assert 'schema' in packet and len(packet['request_id'])==32


def test_reordered_view_and_nonsearch_inputs_rejected_before_estimator(monkeypatch):
    view,pin,profile = fixture()
    chosen = w._choice(choice(),profile)
    monkeypatch.setattr(w.dev,'_fit_predict',lambda *a, **k: pytest.fail('fit before verifying projection'))
    swapped = replace(view, folds=tuple(replace(f,train_indices=o.train_indices,validation_indices=o.validation_indices)
                         for f,o in zip(view.folds,view.folds[::-1],strict=True)))
    for v in (swapped,view.search_csv,replace(view,search_csv=view.search_csv+b'\n')):
        with pytest.raises(ValueError):
            w._measure_view(v,pin,*chosen)


@pytest.mark.parametrize('make_bad',[
    lambda c: c.pop('rule_id'),
    lambda c: c.update(metric_id='accuracy'),
    lambda c: c.update(seed=True),
    lambda c: c.update(extra=True),
    lambda c: c.update(rule_id='strongest'),
    lambda c: c['experiment'].update(feature_cols=['identity']),
    lambda c: c['experiment'].update(feature_cols=['y']),
    lambda c: c['experiment'].update(feature_cols=['__synthetic_group__']),
    lambda c: c['experiment'].pop('preprocessing'),
    lambda c: c['experiment'].update(params={'invalid':3}),
    lambda c: c['experiment'].update(params={'max_iter':True}),
    lambda c: c['experiment'].update(source_code='print(1)'),
    lambda c: c['experiment']['preprocessing']['features'].pop('shade'),
])
def test_unsupported_or_incomplete_action_rejected_never_replaced(make_bad):
    _,_,profile=fixture()
    c=deepcopy(choice())
    make_bad(c)
    with pytest.raises(w.EquivalenceFixtureSearchError,match='^equivalence_search_invalid_choice$'):
        w._choice(c,profile)


def test_explicit_deferral_and_missing_class():
    view,pin,profile=fixture('binary',missing_class=True)
    defer = dict(action='defer',seed=None,rule_id=None,metric_id=None,experiment=None)
    assert w._choice(defer,profile) is None
    with pytest.raises(w.EquivalenceFixtureSearchError):
        w._choice({**defer,'rule_id':'class_prior'},profile)
    with pytest.raises(w.EquivalenceFixtureSearchError,match='^equivalence_search_measurement_failed$'):
        w._measure_view(view,pin,*w._choice(choice('binary'),profile))


class _FakeClock:
    scope = SimpleNamespace(model='test-fixture',effort='high',max_response_bytes=512)
    remaining_seconds = 1
    expired = False

    def check_live(self):
        if self.expired:
            raise ValueError('fixture_clock_expired')


@pytest.mark.parametrize('fault', ['stale_request','stale_digest','extra_key','invalid_json','duplicate_json','oversize','cancel'])
def test_bounded_research_exchange_does_not_retry_or_return_bad_or_late_transcripts(fault):
    _,_,profile=fixture()
    clock = _FakeClock()
    req = w._request(profile,3,clock.scope)
    seen=[]
    def callback(outgoing, *, timeout, max_response_bytes, cancelled):
        seen.append(outgoing)
        assert not cancelled() and timeout==clock.remaining_seconds and max_response_bytes==512
        ans = {'request_id':req['request_id'], 'request_sha256':req['request_sha256'],
               'raw_response':'{"action":"defer","rule_id":null,"seed":null,"metric_id":null,"experiment":null}'}
        if fault=='stale_request': ans['request_id']='0'*32
        if fault=='stale_digest': ans['request_sha256']='0'*64
        if fault=='extra_key': ans['provider_verified']=True
        if fault=='invalid_json': ans['raw_response']='this should never be returned'
        if fault=='duplicate_json': ans['raw_response']='{"action":"defer","action":"measure"}'
        if fault=='oversize': ans['raw_response']='x'*513
        if fault=='cancel': clock.expired=True
        return w.json_bytes(ans)
    with pytest.raises(ValueError) as exc:
        w._receive(clock,callback,req)
    assert str(exc.value) in {'equivalence_search_reply_mismatch','equivalence_search_invalid_choice','fixture_clock_expired'}
    assert len(seen)==1
