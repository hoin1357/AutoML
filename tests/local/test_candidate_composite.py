"""Portable v3.5 combinations of standard and authored model candidates."""

import io

import joblib
import numpy as np
import pandas as pd
import pytest

from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate
from harness.model_lab.candidates.composite import composite_turn
from harness.model_lab.components import CandidateEnsemble
from harness.model_lab.design_package import build_design_package, build_execution_contract
from test_auxiliary_targets import _contract as auxiliary_contract
from test_candidates_assembly import compose, execute, patch
from test_design_package import agreement, config, ontology


pytestmark = pytest.mark.local_contract


def contract(task='regression'):
    package = build_design_package(ontology=ontology(), design_agreement=agreement())
    return build_execution_contract(package, config(task))


def custom(spec, expression, *, prelude=''):
    source = f'''from __future__ import annotations
import numpy as np
{prelude}
def helper(x):
    return {expression}

def fit(train_df, target_col, context):
    return {{'n': len(train_df)}}

def predict(eval_df, model_state, context):
    assert 'outcome' not in eval_df
    return helper(eval_df.x.to_numpy())
'''
    return assemble_candidate(CandidateDesignTurn(action='submit_candidate', source_code=source), spec)


def build(spec, *members, **options):
    return assemble_candidate(composite_turn(members, spec, **options), spec)


def test_equal_blend_isolates_identical_helper_names_and_skips_inner_fits():
    spec = contract()
    bundle = build(spec, custom(spec, 'x + 2'), custom(spec, 'x + 6'))
    module = execute(bundle)
    # One group cannot support inner splits. An unweighted average needs none.
    frame = pd.DataFrame({'x': [1., 2.], 'outcome': [1, 2], 'group': [3, 3]})
    state = module['fit'](frame, 'outcome', {})
    assert state['blend_weights'] == [.5, .5]
    np.testing.assert_array_equal(module['predict'](frame, state, {}), [5., 6.])


@pytest.mark.parametrize('method', ['sigmoid', 'isotonic', 'temperature'])
def test_calibration_mixed_members_preserves_registered_class_order_on_replay(method):
    spec = contract('binary')
    x = np.linspace(0, 1, 90)
    frame = pd.DataFrame({'x': x, 'outcome': np.where(x > .5, 'no', 'yes')})
    bundle = build(spec, custom(spec, 'np.stack([x, 1-x], axis=1)'), compose(spec), calibration=method)
    context = {'classes': ['no', 'yes'], 'seed': 7}
    module = execute(bundle)
    state = module['fit'](frame, 'outcome', context)
    assert state['models'][0]['n'] == len(frame)
    assert state['postprocessor']['mode'] == method
    pred = module['predict'](frame, state, context)
    assert 0 <= pred[-1] < pred[0] <= 1
    stream = io.BytesIO()
    joblib.dump(state, stream)
    stream.seek(0)
    replay = execute(bundle)['predict'](frame, joblib.load(stream), context)
    np.testing.assert_allclose(pred, replay, atol=1e-12, rtol=0)


def test_auxiliary_outcome_reaches_only_authored_fit_in_mixed_blend():
    spec = auxiliary_contract()
    standard = patch(spec, compose(spec), ('feature_transform', '''
def feature_transform(frame, context):
    assert "late" not in frame
    return pd.DataFrame(index=frame.index)
'''))
    authored = assemble_candidate(CandidateDesignTurn(action='submit_candidate', source_code='''
def fit(train_df, target_col, context):
    return float(train_df.late.mean())

def predict(eval_df, model_state, context):
    assert "late" not in eval_df
    return [model_state] * len(eval_df)
'''), spec)
    frame = pd.DataFrame({'x': np.arange(30), 'outcome': ['yes', 'no'] * 15, 'late': .25})
    context = {'classes': ['no', 'yes']}
    module = execute(build(spec, standard, authored, calibration='sigmoid'))
    state = module['fit'](frame, 'outcome', context)
    assert state['models'][1] == .25
    assert np.isfinite(module['predict'](frame, state, context)).all()


def test_temperature_scales_overconfidence_without_moving_midpoint():
    spec = contract('binary')
    module = execute(build(spec, custom(spec, 'x'), calibration='temperature'))
    frame = pd.DataFrame({'x': [.99] * 10 + [.01] * 10,
                          'outcome': (['yes'] * 7 + ['no'] * 10 + ['yes'] * 3)})
    context = {'classes': ['no', 'yes']}
    state = module['fit'](frame, 'outcome', context)
    pred = module['predict'](pd.DataFrame({'x': [.01, .5, .99]}), state, context)
    np.testing.assert_allclose(pred, [.3, .5, .7], atol=1e-5)


def test_learned_weights_only_use_primary_rows_and_never_overlap_groups():
    frame = pd.DataFrame({'x': np.tile([0, 0, 0, 1], 9), 'group': np.arange(36) // 4})
    frame['outcome'] = frame.x
    frame['extra'] = frame.x + 4
    calls = []

    def member(constant):
        def fit(train_df, target_col, context):
            assert 'extra' in train_df
            return set(train_df.group)

        def predict(eval_df, model_state, context):
            assert not model_state.intersection(eval_df.group)
            assert 'outcome' not in eval_df and 'extra' not in eval_df
            calls.extend(eval_df.group)
            return np.full(len(eval_df), constant)

        return fit, predict

    model = CandidateEnsemble('regression', [lambda: member(0.), lambda: member(1.)], weighting='learned')
    state = model.fit(frame, 'outcome', {
        'group_col': 'group', 'auxiliary_target_cols': ['extra'],
        'primary_slice': {'column': 'x', 'slice_id': 'primary', 'op': 'eq', 'value': 1},
    })
    assert sorted(calls) == sorted(list(range(9)) * 2)
    assert state['blend_weights'][1] == pytest.approx(1)


def test_inner_calibration_purges_unsettled_labels_and_outer_history():
    dates = pd.date_range('2024-01-01', periods=32, tz='UTC')
    table = pd.DataFrame({'origin': dates, 'settled': dates + pd.Timedelta(days=1),
                          'available': dates, 'x': range(32), 'outcome': range(32)})
    table.loc[3, 'available'] = dates[20]
    checked, fits = [], []

    def member():
        def fit(train, target_col, context):
            if len(train) < len(table):
                fits.append(context['history_cutoff'])
                pd.testing.assert_frame_equal(train, context['history_df'])
            return max(train.settled.max(), train.available.max())

        def predict(held, state, context):
            cutoff = held.origin.min()
            assert state < cutoff
            assert context['history_cutoff'] == cutoff
            expected = table[(table.settled < cutoff) & (table.available < cutoff)].tail(3)
            pd.testing.assert_frame_equal(context['history_df'], expected.reset_index(drop=True))
            assert set(held) == {'x', 'origin'}
            assert held.origin.nunique() == 1
            checked.append(cutoff)
            return held.x.to_numpy()

        return fit, predict

    model = CandidateEnsemble('regression', [member], calibration='residual_median')
    state = model.fit(table, 'outcome', {
        'origin_col': 'origin', 'target_on_col': 'settled', 'available_on_col': 'available',
        'history_policy': 'rolling_observed', 'history_df': table, 'history_max_origins': 3,
    })
    assert fits == list(dates[8::8])
    assert checked == list(dates[8:])
    assert 'blend_weights' not in state
    assert state['postprocessor']['offset'] == 0


def test_time_batches_without_history_align_unsorted_rows_and_reject_hidden_cohorts():
    dates = pd.date_range('2025-01-01', periods=12, tz='UTC')
    frame = pd.DataFrame({'t': dates.repeat(2), 'x': np.arange(24), 'y': np.arange(24)})
    frame = frame.sample(frac=1, random_state=2)
    context = {'origin_col': 't', 'history_enabled': False, 'history_df': None}
    checked = []

    def member():
        def predict(held, state, context):
            assert len(held) == 2 and held.t.nunique() == 1
            assert context['history_df'] is None
            checked.append(held.t.iloc[0])
            return held.x
        return (lambda train, target, context: {}), predict

    model = CandidateEnsemble('regression', [member], calibration='linear_affine')
    state = model.fit(frame, 'y', context)
    assert state['postprocessor']['slope'] == pytest.approx(1)
    assert checked == list(dates[3:])
    context['cohort_on_col'] = 'hidden'
    with pytest.raises(ValueError, match='cohort'):
        model.fit(frame, 'y', context)
    with pytest.raises(ValueError, match='cohort'):
        CandidateEnsemble('regression', [member, member], weighting='learned').fit(frame, 'y', context)
    assert CandidateEnsemble('regression', [member, member]).fit(frame, 'y', context)['blend_weights'] == [.5, .5]


def test_reject_duplicate_mismatched_forged_and_recursive_sources():
    spec = contract()
    a, b = custom(spec, 'x'), custom(spec, '1-x')
    blend = build(spec, a, b)
    for other in (a, custom(contract('binary'), 'x'), b.model_copy(update={'bundle_id': 'fake'}), blend):
        with pytest.raises(ValueError):
            composite_turn([a, other], spec)
    with pytest.raises(ValueError, match='calibration'):
        composite_turn([a], spec, calibration='sigmoid')
    with pytest.raises(ValueError, match='single'):
        composite_turn([a], spec)
