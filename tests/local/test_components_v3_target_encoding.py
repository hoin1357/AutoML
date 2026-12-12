"""Target encoding uses fold-local priors and labels available at the prediction origin."""

import json

import numpy as np
import pandas as pd
import pytest

from harness.model_lab.components.preprocessing import FoldSafeTargetEncoder


def test_static_oof_smooths_using_the_fold_prior_and_restores_inference_state():
    frame = pd.DataFrame({'category': ['a', 'b', 'a', None], 'kind': ['x', 'x', 'y', 'y']},
                         index=[5, 2, 5, 8])
    targets = [100, 20, 10, 30]
    splits = [([2, 3], [0, 1]), ([0, 1], [2, 3])]
    encoder = FoldSafeTargetEncoder(smoothing=1)
    actual = encoder.fit_transform(frame, targets, splits=splits)

    np.testing.assert_allclose(actual, [[15, 20], [20, 20], [80, 60], [60, 60]])
    restored = FoldSafeTargetEncoder.from_state(json.loads(json.dumps(encoder.state_)))
    evaluate = pd.DataFrame({'kind': ['x', 'new', 'new'], 'category': ['a', None, 'missing:']})
    np.testing.assert_allclose(restored.transform(evaluate), [[50, 160 / 3], [35, 40], [40, 40]])


def test_group_oof_keeps_the_whole_group_out():
    frame = pd.DataFrame({'category': ['shared', 'new-a', 'shared', 'new-b', 'shared', 'new-c']})
    targets = [100, 102, 20, 22, 4, 6]
    groups = ['a', 'a', 'b', 'b', 'c', 'c']
    encoded = FoldSafeTargetEncoder(n_splits=3, smoothing=0).fit_transform(frame, targets, groups=groups)
    np.testing.assert_allclose(encoded[:, 0], [12, 13, 52, 53, 60, 61])


@pytest.mark.parametrize(('splits', 'groups', 'message'), [
    ([([0, 1], [1, 2]), ([1, 2], [0])], None, 'without train overlap'),
    ([([0], [1]), ([0], [1, 2])], None, 'hold out each row once'),
    ([([0], [1, 2])], None, 'hold out every row'),
    ([([0, 0], [1, 2]), ([1, 2], [0])], None, 'unique, nonempty and in range'),
    ([([0.5], [1, 2]), ([1, 2], [0])], None, 'unique, nonempty and in range'),
    ([([0], [1, 2]), ([1, 2], [0])], [None, None, 'c'], 'groups must not overlap'),
])
def test_static_oof_rejects_unsafe_custom_splits(splits, groups, message):
    frame = pd.DataFrame({'category': ['a', 'a', 'a']})
    with pytest.raises(ValueError, match=message):
        FoldSafeTargetEncoder().fit_transform(frame, [1, 2, 3], splits=splits, groups=groups)


@pytest.mark.parametrize('rolling_observed', [False, True])
def test_chronological_oof_excludes_same_origin_future_events_and_unpublished_targets(rolling_observed):
    frame = pd.DataFrame({'category': pd.Categorical(['a', 'a', 'a', 'b', 'a', 'a', None, 'b'])},
                         index=[3, 8, 8, 2, 1, 4, 1, 7])
    origins = pd.to_datetime(['2026-01-04', '2026-01-02', '2026-01-02', '2026-01-01', '2026-01-03',
                              '2026-01-05', '2026-01-04', '2026-01-07'], utc=True)
    events = pd.to_datetime(['2026-01-06', '2026-01-01', '2026-01-01', '2026-01-01', '2026-01-03',
                              '2026-01-05', '2026-01-01', '2026-01-07'], utc=True)
    publications = pd.to_datetime(['2026-01-04', '2026-01-02', '2026-01-02', '2026-01-02', '2026-01-06',
                                    '2026-01-05', '2026-01-04', '2026-01-07'], utc=True)
    targets = np.array([500, 20, 80, 10, 200, 7, 90, 1000], dtype=float)
    encoder = FoldSafeTargetEncoder(smoothing=2, cold_start=-5)
    clocks = {'prediction_at': origins, 'target_on': events, 'label_known_at': publications,
              'rolling_observed': rolling_observed}
    encoded = encoder.fit_transform(frame, targets, **clocks)

    expected = []
    for origin, category in zip(origins, frame.category):
        published = publications < origin if rolling_observed else publications <= origin
        eligible = (origins < origin) & (events < origin) & published
        prior = targets[eligible].mean() if eligible.any() else -5
        same = frame.category.isna() if pd.isna(category) else frame.category.eq(category)
        local = targets[eligible & same.to_numpy()]
        expected.append((local.sum() + 2 * prior) / (len(local) + 2))
    np.testing.assert_allclose(encoded[:, 0], expected)
    changed = targets.copy()
    changed[[0, 1, 2, 4, 5, 6, 7]] += 100_000
    reencoded = FoldSafeTargetEncoder(smoothing=2, cold_start=-5).fit_transform(frame, changed, **clocks)
    np.testing.assert_array_equal(reencoded[[1, 2, 3]], encoded[[1, 2, 3]])


@pytest.mark.parametrize('rolling_observed', [False, True])
def test_chronological_inference_requires_the_fitted_history_to_have_matured(rolling_observed):
    train = pd.DataFrame({'category': ['a', 'b']})
    encoder = FoldSafeTargetEncoder(smoothing=0).fit(
        train, [4, 8], prediction_at=['2026-01-01', '2026-01-02'],
        target_on=['2026-01-02', '2026-01-03'], label_known_at=['2026-01-03', '2026-01-04'],
        rolling_observed=rolling_observed,
    )
    restored = FoldSafeTargetEncoder.from_state(json.loads(json.dumps(encoder.state_)))
    evaluate = pd.DataFrame({'category': ['a', 'unseen']})
    with pytest.raises(ValueError, match='prediction_at must match'):
        restored.transform(evaluate)
    with pytest.raises(ValueError, match='history matures'):
        restored.transform(evaluate, prediction_at=['2026-01-03', '2026-01-05'])
    if rolling_observed:
        with pytest.raises(ValueError, match='history matures'):
            restored.transform(evaluate, prediction_at=['2026-01-04', '2026-01-05'])
    first = '2026-01-05' if rolling_observed else '2026-01-04'
    np.testing.assert_array_equal(restored.transform(evaluate, prediction_at=[first, '2026-01-05']), [[4], [6]])


def test_publication_is_a_strict_event_bound_when_event_clock_is_unknown():
    frame = pd.DataFrame({'category': ['a', 'a', 'a']})
    clocks = ['2026-01-01', '2026-01-02', '2026-01-03']
    result = FoldSafeTargetEncoder().fit_transform(frame, [1, 10, 100], prediction_at=clocks,
                                                  label_known_at=['2026-01-02', *clocks[1:]])
    np.testing.assert_allclose(result[:, 0], [0, 0, 5.5])


@pytest.mark.parametrize('timing', [
    {'rolling_observed': True},
    {'prediction_at': ['2026-01-01', '2026-01-02']},
    {'label_known_at': ['2026-01-01', '2026-01-02']},
    {'prediction_at': ['2026-01-01'], 'target_on': ['2026-01-02', '2026-01-03']},
    {'prediction_at': ['2026-01-01', '2026-01-02'], 'label_known_at': ['2026-01-02', None]},
])
def test_chronological_encoding_refuses_incomplete_clocks(timing):
    frame = pd.DataFrame({'category': ['a', 'a']})
    with pytest.raises(ValueError):
        FoldSafeTargetEncoder().fit_transform(frame, [1, 2], **timing)
