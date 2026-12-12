"""Public target encoding and a training-internal stack on held-out rows."""

import json
import sys
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest

from mlkit import FoldSafeTargetEncoder, fold_safe_target_encode


def test_public_target_encoding_excludes_own_labels_and_replays_frozen_state():
    frame = pd.DataFrame({'category': ['a', 'b', 'a', 'c']}, index=[9, 3, 9, 1])
    targets = np.array([10., 20., 40., 50.])
    splits = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
    encoded, saved = fold_safe_target_encode(frame, targets, smoothing=0, splits=splits)
    np.testing.assert_array_equal(encoded[:, 0], [40, 45, 10, 15])

    targets[:2] += 1000
    changed, _ = fold_safe_target_encode(frame, targets, smoothing=0, splits=splits)
    np.testing.assert_array_equal(changed[:2], encoded[:2])

    encoder = FoldSafeTargetEncoder.from_state(json.loads(json.dumps(saved)))
    held_out = pd.DataFrame({'category': ['a', 'unseen']})
    np.testing.assert_array_equal(encoder.transform(held_out)[:, 0], [25, 30])


def test_public_target_encoding_preserves_maturity_clocks():
    frame = pd.DataFrame({'category': ['a', 'a', 'a', 'a']})
    origins = pd.date_range('2025-01-01', periods=len(frame))
    publications = origins + pd.Timedelta(days=1)
    encoded, saved = fold_safe_target_encode(
        frame, [10, 30, 1_000, 2_000], prediction_at=origins, target_on=origins,
        label_known_at=publications, rolling_observed=True,
    )
    np.testing.assert_array_equal(encoded[:, 0], [0, 0, 10, 20])

    encoder = FoldSafeTargetEncoder.from_state(saved)
    with pytest.raises(ValueError, match='history matures'):
        encoder.transform(frame.iloc[:1], prediction_at=publications[-1:])
    future = publications[-1:] + pd.Timedelta(days=1)
    np.testing.assert_allclose(encoder.transform(frame.iloc[:1], prediction_at=future), [[760.]])


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows guarded worker required')
def test_eight_core_worker_scores_nested_oof_stack_on_outer_groups(tmp_path, monkeypatch):
    pytest.importorskip('lightgbm')
    from harness.model_lab import kitchen, referee
    from harness.model_lab.runtime.common import worker_thread_environment

    monkeypatch.setenv('HARNESS_WORKER_THREADS', '8')
    if worker_thread_environment()['MODEL_LAB_NUM_THREADS'] != '8':
        pytest.skip('The 8-core worker regression needs eight available CPUs')
    monkeypatch.setenv('HARNESS_KITCHEN_BACKEND', 'windows_guarded')
    monkeypatch.setenv('HARNESS_REFEREE_LEDGER', str(tmp_path / 'ledger'))

    source = dedent('''
        import numpy as np
        from mlkit import (
            FoldSafeTargetEncoder, fit_estimator, fold_safe_target_encode, inner_splits,
            make_standard_estimator, predict_estimator,
        )

        def fit_linear(features, y):
            model = make_standard_estimator('linear_regularized', task='regression', params={'alpha': 0.})
            return fit_estimator(model, features, y, task='regression')

        def fit_bases(frame, target_col, group_col):
            y = frame[target_col]
            linear = fit_linear(frame[['x']].to_numpy(), y)
            encoded, encoder = fold_safe_target_encode(
                frame[['category']], y, groups=frame[group_col], n_splits=3, smoothing=0,
            )
            tree = make_standard_estimator('lightgbm', task='regression', params={
                'n_estimators': 1, 'num_leaves': 2, 'learning_rate': 1., 'min_child_samples': 2,
            })
            tree = fit_estimator(tree, encoded, y, task='regression')
            assert tree.n_jobs == 8
            return {'linear': linear, 'tree': tree, 'encoder': encoder}

        def base_predictions(frame, state):
            encoder = FoldSafeTargetEncoder.from_state(state['encoder'])
            encoded = encoder.transform(frame[['category']])
            return np.column_stack([
                predict_estimator(state['linear'], frame[['x']].to_numpy(), task='regression'),
                predict_estimator(state['tree'], encoded, task='regression'),
            ])

        def fit(train_df, target_col, context):
            group_col = context['group_col']
            folds = inner_splits(train_df, target_col, group_col=group_col, n_inner_folds=3)
            meta_features = np.empty((len(train_df), 2))
            covered = np.zeros(len(train_df), dtype=bool)
            for train_indices, valid_indices in folds:
                train, valid = train_df.iloc[train_indices], train_df.iloc[valid_indices]
                assert set(train[group_col]).isdisjoint(valid[group_col])
                assert not covered[valid_indices].any()
                bases = fit_bases(train, target_col, group_col)
                meta_features[valid_indices] = base_predictions(valid.drop(columns=target_col), bases)
                covered[valid_indices] = True
            assert covered.all()
            meta = fit_linear(meta_features, train_df[target_col])
            return {'meta': meta, 'bases': fit_bases(train_df, target_col, group_col),
                    'diagnostics': {'sample_count': int(covered.sum())}}

        def predict(eval_df, model_state, context):
            assert context['target_col'] not in eval_df.columns
            features = base_predictions(eval_df, model_state['bases'])
            return predict_estimator(model_state['meta'], features, task='regression')
    ''')
    candidate = tmp_path / 'stack.py'
    candidate.write_text(source, encoding='utf-8')
    development = pd.DataFrame([
        {'group': group, 'x': x, 'category': category, 'y': 10 + 3 * x + effect}
        for group in range(18)
        for x in (-1., 1.)
        for category, effect in [('a', -8.), ('b', 8.)]
    ])
    recipe = {
        'task': 'regression', 'target_col': 'y', 'split_mode': 'group_kfold', 'group_col': 'group',
        'n_splits': 2, 'feature_cols': ['x', 'category'], 'holdout_sha256': 'f' * 64,
    }

    report = referee.run_development(
        candidate, recipe, development.to_csv(index=False).encode(), tmp_path / 'run', evaluate_confirmation=False,
    )

    assert report['status'] == 'QUALIFIED'
    assert report['metrics']['mae'] < 1e-6
    assert report['leakage_checks']['passed']
    assert report['reproducibility']['max_error'] <= kitchen.PARITY_TOLERANCE
    assert [fold['training_diagnostics']['diagnostics']['sample_count'] for fold in report['folds']] == [36, 36]
