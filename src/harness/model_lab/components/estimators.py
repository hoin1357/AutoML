"""Deterministic CPU factories. Optional libraries are imported only on request."""

from contextlib import contextmanager
from contextvars import ContextVar
import os

from .objectives import validate_objective
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from threadpoolctl import threadpool_limits


_ACTIVE_THREADS = ContextVar('model_lab_active_threads', default=None)
_FACTORY_CONTROLLED_PARAMS = frozenset({
    'objective', 'loss', 'loss_function', 'random_state', 'random_seed', 'seed',
    'n_jobs', 'nthread', 'num_threads', 'num_thread', 'thread_count', 'allow_writing_files',
    'task_type', 'device', 'device_type', 'gpu_id', 'tree_method', 'deterministic',
    'force_col_wise', 'force_row_wise', 'data_random_seed', 'feature_fraction_seed',
    'bagging_seed', 'drop_seed', 'extra_seed', 'train_dir', 'snapshot_file', 'save_snapshot',
    'output_model', 'output_result', 'input_model', 'log_cout', 'log_cerr', 'callbacks',
    'early_stopping', 'early_stopping_rounds', 'validation_fraction',
    'od_type', 'od_wait', 'od_pval', 'use_best_model', 'eval_fraction',
})


def _thread_limit(execution_profile=None, *, configured=None):
    if execution_profile not in {None, 'official_reproducible', 'screen_fast'}:
        raise ValueError('execution_profile must be official_reproducible or screen_fast.')
    worker_limit = os.environ.get('MODEL_LAB_NUM_THREADS')
    if worker_limit is not None:
        try:
            return max(1, int(worker_limit))
        except ValueError:
            return 1
    if execution_profile is not None:
        # Isolated workers receive the resolved limit before importing components.
        from ..runtime.common import worker_thread_environment

        return int(worker_thread_environment(execution_profile)['MODEL_LAB_NUM_THREADS'])
    return configured if type(configured) is int and configured > 0 else 1


@contextmanager
def _estimator_thread_scope(estimator, execution_profile=None):
    name = type(estimator).__module__.split('.')[0]
    configured = getattr(estimator, '_model_lab_num_threads', None)
    if name == 'catboost':
        configured = estimator.get_param('thread_count')
    elif name in {'lightgbm', 'xgboost'}:
        configured = estimator.n_jobs
    limit = _thread_limit(execution_profile, configured=configured)
    active = _ACTIVE_THREADS.get()
    if active is not None and active <= limit:
        yield active
        return
    token = _ACTIVE_THREADS.set(limit)
    try:
        with threadpool_limits(limits=limit):
            yield limit
    finally:
        _ACTIVE_THREADS.reset(token)


class _ThreadLimited:
    # sklearn's histogram estimators have no n_jobs parameter. Scope OpenMP/BLAS
    # limits to each operation, including direct use outside ModularPipeline.
    def fit(self, *args, **kwargs):
        with _estimator_thread_scope(self):
            return super().fit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        with _estimator_thread_scope(self):
            return super().predict(*args, **kwargs)

    def predict_proba(self, *args, **kwargs):
        with _estimator_thread_scope(self):
            return super().predict_proba(*args, **kwargs)


class _HistRegressor(_ThreadLimited, HistGradientBoostingRegressor):
    pass


class _HistClassifier(_ThreadLimited, HistGradientBoostingClassifier):
    pass


class _Ridge(_ThreadLimited, Ridge):
    pass


class _LogisticRegression(_ThreadLimited, LogisticRegression):
    pass


class _HuberRegressor(_ThreadLimited, HuberRegressor):
    pass


class _QuantileRegressor(_ThreadLimited, QuantileRegressor):
    pass


def make_standard_estimator(estimator_id, *, task, objective=None, seed=42, params=None,
                            execution_profile=None):
    """Build a seeded CPU model and prevent CatBoost from writing output files.

    quantile and delta configure losses; LightGBM Huber uses huber_alpha instead
    of delta, and XGBoost uses its native pseudo-Huber loss. Backend loss/seed/thread
    aliases cannot override the contract. Rankers need query groups at fit time.
    """
    threads = _thread_limit(execution_profile)
    options = dict(params or {})
    objective = validate_objective(task, estimator_id, objective, **options)
    quantile, delta = options.pop('quantile', 0.5), options.pop('delta', 1.35)
    huber_alpha = options.pop('huber_alpha', 0.9)
    bad = _FACTORY_CONTROLLED_PARAMS & options.keys()
    if bad:
        raise ValueError(f'Factory-controlled parameters cannot be overridden: {sorted(bad)}.')
    classifier = task in {'binary', 'multiclass'}
    if estimator_id == 'linear_regularized':
        if classifier:
            # Joblib can launch subprocesses for multiclass fits in sklearn 1.7.
            model = _LogisticRegression(**{'max_iter': 1000, **options, 'random_state': seed, 'n_jobs': 1})
        elif objective == 'mse':
            model = _Ridge(**{**options, 'random_state': seed, 'solver': 'lsqr'})
        elif objective == 'huber':
            model = _HuberRegressor(**{'max_iter': 500, **options, 'epsilon': delta})
        else:
            model = _QuantileRegressor(**{'alpha': 0.01, **options, 'quantile': quantile if objective == 'quantile' else 0.5,
                                        'solver': 'highs', 'solver_options': {'threads': 1}})
        model._model_lab_num_threads = threads
        return model
    if estimator_id == 'hist_gbdt':
        cls = _HistClassifier if classifier else _HistRegressor
        loss = 'log_loss' if classifier else {'mse': 'squared_error', 'mae': 'absolute_error', 'quantile': 'quantile'}[objective]
        extra = {'quantile': quantile} if objective == 'quantile' else {}
        model = cls(**{'max_iter': 100, **options, **extra, 'loss': loss, 'random_state': seed, 'early_stopping': False})
        model._model_lab_num_threads = threads
        return model
    if estimator_id == 'lightgbm':
        from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
        cls = LGBMRanker if task == 'ranking' else LGBMClassifier if classifier else LGBMRegressor
        aliases = {'min_data_in_leaf', 'feature_fraction', 'bagging_fraction', 'bagging_freq',
                   'lambda_l1', 'lambda_l2', 'num_iterations', 'max_bin', 'min_sum_hessian_in_leaf'}
        # Generated designs can repeat the quiet default without changing
        # the worker's logging policy. Other logging modes stay unsupported.
        if type(options.get('verbosity')) is int and options['verbosity'] == -1:
            options.pop('verbosity')
        unknown = options.keys() - cls().get_params().keys() - aliases
        if unknown:
            raise ValueError(f'Unsupported LightGBM parameters/aliases: {sorted(unknown)}.')
        loss = {'mse': 'regression', 'mae': 'regression_l1', 'huber': 'huber', 'quantile': 'quantile',
                'ranking': 'lambdarank', 'logloss': 'binary' if task == 'binary' else 'multiclass'}[objective]
        extra = {'alpha': quantile} if objective == 'quantile' else {'alpha': huber_alpha} if objective == 'huber' else {}
        return cls(**{'n_estimators': 100, 'verbosity': -1, **options, **extra, 'objective': loss,
                      'random_state': seed, 'n_jobs': threads, 'deterministic': True, 'force_col_wise': True, 'device_type': 'cpu'})
    if estimator_id == 'catboost':
        from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor
        cls = CatBoostRanker if task == 'ranking' else CatBoostClassifier if classifier else CatBoostRegressor
        loss = {'mse': 'RMSE', 'mae': 'MAE', 'huber': f'Huber:delta={delta}', 'quantile': f'Quantile:alpha={quantile}',
                'ranking': 'YetiRank', 'logloss': 'Logloss' if task == 'binary' else 'MultiClass'}[objective]
        return cls(**{'iterations': 100, 'verbose': False, **options, 'loss_function': loss, 'random_seed': seed,
                      'thread_count': threads, 'allow_writing_files': False, 'task_type': 'CPU'})
    from xgboost import XGBClassifier, XGBRanker, XGBRegressor
    cls = XGBRanker if task == 'ranking' else XGBClassifier if classifier else XGBRegressor
    loss = {'mse': 'reg:squarederror', 'mae': 'reg:absoluteerror', 'huber': 'reg:pseudohubererror',
            'quantile': 'reg:quantileerror', 'ranking': 'rank:ndcg',
            'logloss': 'binary:logistic' if task == 'binary' else 'multi:softprob'}[objective]
    extra = {'quantile_alpha': quantile} if objective == 'quantile' else {'huber_slope': delta} if objective == 'huber' else {}
    return cls(**{'n_estimators': 100, **options, **extra, 'objective': loss, 'random_state': seed,
                  'n_jobs': threads, 'tree_method': 'hist', 'device': 'cpu'})
