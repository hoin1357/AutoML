"""Deterministic CPU factories. Optional libraries are imported only on request."""

from .objectives import validate_objective
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from threadpoolctl import threadpool_limits


class _SingleThread:
    # sklearn's histogram estimators have no n_jobs parameter. Scope OpenMP/BLAS
    # limits to each operation, including direct use outside ModularPipeline.
    def fit(self, *args, **kwargs):
        with threadpool_limits(limits=1):
            return super().fit(*args, **kwargs)

    def predict(self, *args, **kwargs):
        with threadpool_limits(limits=1):
            return super().predict(*args, **kwargs)

    def predict_proba(self, *args, **kwargs):
        with threadpool_limits(limits=1):
            return super().predict_proba(*args, **kwargs)


class _HistRegressor(_SingleThread, HistGradientBoostingRegressor):
    pass


class _HistClassifier(_SingleThread, HistGradientBoostingClassifier):
    pass


class _Ridge(_SingleThread, Ridge):
    pass


class _LogisticRegression(_SingleThread, LogisticRegression):
    pass


class _HuberRegressor(_SingleThread, HuberRegressor):
    pass


class _QuantileRegressor(_SingleThread, QuantileRegressor):
    pass


def make_standard_estimator(estimator_id, *, task, objective=None, seed=42, params=None):
    """Build a model with forced seed, one thread and no CatBoost output files.

    quantile and delta configure losses; LightGBM Huber uses huber_alpha instead
    of delta, and XGBoost uses its native pseudo-Huber loss. Backend loss/seed/thread
    aliases cannot override the contract. Rankers need query groups at fit time.
    """
    options = dict(params or {})
    objective = validate_objective(task, estimator_id, objective, **options)
    quantile, delta = options.pop('quantile', 0.5), options.pop('delta', 1.35)
    huber_alpha = options.pop('huber_alpha', 0.9)
    forbidden = {'objective', 'loss', 'loss_function', 'random_state', 'random_seed', 'seed',
                 'n_jobs', 'nthread', 'num_threads', 'num_thread', 'thread_count', 'allow_writing_files',
                 'task_type', 'device', 'device_type', 'gpu_id', 'tree_method', 'deterministic',
                 'force_col_wise', 'force_row_wise', 'data_random_seed', 'feature_fraction_seed',
                 'bagging_seed', 'drop_seed', 'extra_seed', 'train_dir', 'snapshot_file', 'save_snapshot',
                 'output_model', 'output_result', 'input_model', 'log_cout', 'log_cerr', 'callbacks',
                 'early_stopping', 'early_stopping_rounds', 'validation_fraction',
                 'od_type', 'od_wait', 'od_pval', 'use_best_model', 'eval_fraction'}
    bad = forbidden & options.keys()
    if bad:
        raise ValueError(f'Factory-controlled parameters cannot be overridden: {sorted(bad)}.')
    classifier = task in {'binary', 'multiclass'}
    if estimator_id == 'linear_regularized':
        if classifier:
            return _LogisticRegression(**{'max_iter': 1000, **options, 'random_state': seed, 'n_jobs': 1})
        if objective == 'mse':
            return _Ridge(**{**options, 'random_state': seed, 'solver': 'lsqr'})
        if objective == 'huber':
            return _HuberRegressor(**{'max_iter': 500, **options, 'epsilon': delta})
        return _QuantileRegressor(**{'alpha': 0.01, **options, 'quantile': quantile if objective == 'quantile' else 0.5,
                                    'solver': 'highs', 'solver_options': {'threads': 1}})
    if estimator_id == 'hist_gbdt':
        cls = _HistClassifier if classifier else _HistRegressor
        loss = 'log_loss' if classifier else {'mse': 'squared_error', 'mae': 'absolute_error', 'quantile': 'quantile'}[objective]
        extra = {'quantile': quantile} if objective == 'quantile' else {}
        return cls(**{'max_iter': 100, **options, **extra, 'loss': loss, 'random_state': seed, 'early_stopping': False})
    if estimator_id == 'lightgbm':
        from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
        cls = LGBMRanker if task == 'ranking' else LGBMClassifier if classifier else LGBMRegressor
        aliases = {'min_data_in_leaf', 'feature_fraction', 'bagging_fraction', 'bagging_freq',
                   'lambda_l1', 'lambda_l2', 'num_iterations', 'max_bin', 'min_sum_hessian_in_leaf'}
        unknown = options.keys() - cls().get_params().keys() - aliases
        if unknown:
            raise ValueError(f'Unsupported LightGBM parameters/aliases: {sorted(unknown)}.')
        loss = {'mse': 'regression', 'mae': 'regression_l1', 'huber': 'huber', 'quantile': 'quantile',
                'ranking': 'lambdarank', 'logloss': 'binary' if task == 'binary' else 'multiclass'}[objective]
        extra = {'alpha': quantile} if objective == 'quantile' else {'alpha': huber_alpha} if objective == 'huber' else {}
        return cls(**{'n_estimators': 100, 'verbosity': -1, **options, **extra, 'objective': loss,
                      'random_state': seed, 'n_jobs': 1, 'deterministic': True, 'force_col_wise': True, 'device_type': 'cpu'})
    if estimator_id == 'catboost':
        from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor
        cls = CatBoostRanker if task == 'ranking' else CatBoostClassifier if classifier else CatBoostRegressor
        loss = {'mse': 'RMSE', 'mae': 'MAE', 'huber': f'Huber:delta={delta}', 'quantile': f'Quantile:alpha={quantile}',
                'ranking': 'YetiRank', 'logloss': 'Logloss' if task == 'binary' else 'MultiClass'}[objective]
        return cls(**{'iterations': 100, 'verbose': False, **options, 'loss_function': loss, 'random_seed': seed,
                      'thread_count': 1, 'allow_writing_files': False, 'task_type': 'CPU'})
    from xgboost import XGBClassifier, XGBRanker, XGBRegressor
    cls = XGBRanker if task == 'ranking' else XGBClassifier if classifier else XGBRegressor
    loss = {'mse': 'reg:squarederror', 'mae': 'reg:absoluteerror', 'huber': 'reg:pseudohubererror',
            'quantile': 'reg:quantileerror', 'ranking': 'rank:ndcg',
            'logloss': 'binary:logistic' if task == 'binary' else 'multi:softprob'}[objective]
    extra = {'quantile_alpha': quantile} if objective == 'quantile' else {'huber_slope': delta} if objective == 'huber' else {}
    return cls(**{'n_estimators': 100, **options, **extra, 'objective': loss, 'random_state': seed,
                  'n_jobs': 1, 'tree_method': 'hist', 'device': 'cpu'})
