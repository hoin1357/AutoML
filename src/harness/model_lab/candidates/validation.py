"""Host-side checks for approved inputs, library requests and patch signatures."""

import ast
import re

from ..components import ModularPipeline, validate_combination
from ..kitchen import KitchenSecurityError, validate_extra_allowed_modules


SLOT_SIGNATURES = {
    "feature_transform": (("frame", "context"), ()),
    "estimator_factory": (("estimator_id",), ("task", "objective", "seed", "params")),
    "objective": (("task", "estimator_id", "context"), ()),
    "target_transform": (("task", "context"), ()),
    "postprocessor": (("prediction", "postprocess_state", "context"), ()),
}


def validate_library_request(package_name: str, import_name: str) -> None:
    """Accept plain distribution/module names, never pip flags, URLs or paths.

    This validates a proposal only. Installation and import approval belong to
    the host; no request field is ever copied into extra_allowed_modules.
    """
    if not isinstance(package_name, str) or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", package_name):
        raise KitchenSecurityError("Library package_name must be a plain distribution name.")
    validate_extra_allowed_modules((import_name, package_name.replace("-", "_").replace(".", "_")))


def validate_slot_signature(slot: str, source: str) -> ast.FunctionDef:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid slot Python source.") from exc
    if slot not in SLOT_SIGNATURES or len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("A slot patch must contain exactly one synchronous function.")
    function = tree.body[0]
    args = function.args
    positional, keywords = SLOT_SIGNATURES[slot]
    if (function.name != slot or function.decorator_list or function.returns is not None
            or args.posonlyargs or args.vararg or args.kwarg or args.defaults
            or tuple(arg.arg for arg in args.args) != positional
            or tuple(arg.arg for arg in args.kwonlyargs) != keywords
            or any(arg.annotation is not None for arg in (*args.args, *args.kwonlyargs))):
        raise ValueError(f"Invalid {slot} slot signature; expected {positional}, keyword-only {keywords}.")
    if slot == "estimator_factory":
        expected = (None, "None", "42", "None")
        actual = tuple(None if value is None else ast.unparse(value) for value in args.kw_defaults)
        if actual != expected:
            raise ValueError("estimator_factory defaults must be task required, objective=None, seed=42, params=None.")
    # Global/nonlocal writes could rebind protected entrypoints or other slots.
    if any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(function)):
        raise ValueError("Slot patches cannot write global/nonlocal bindings.")
    return function


def validate_entrypoints(source: str) -> None:
    tree = ast.parse(source)
    for name, arguments in (("fit", ("train_df", "target_col", "context")),
                            ("predict", ("eval_df", "model_state", "context"))):
        functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
        if len(functions) != 1 or not isinstance(functions[0], ast.FunctionDef):
            raise ValueError(f"Candidate must define exactly one synchronous {name} function.")
        node = functions[0]
        args = node.args
        if (node.decorator_list or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
                or args.defaults or tuple(arg.arg for arg in args.args) != arguments):
            raise ValueError(f"Candidate {name} signature must be {arguments}.")


def validate_pipeline_spec(spec, contract) -> dict:
    """Resolve a spec without permitting it to redefine execution authority."""
    if spec.task is not None and spec.task != contract.task:
        raise ValueError("PipelineSpec cannot override contract task.")
    if spec.target_col is not None and spec.target_col != contract.target_col:
        raise ValueError("PipelineSpec cannot override contract target_col.")
    columns = spec.feature_cols if spec.feature_cols is not None else contract.feature_cols
    if not columns or len(set(columns)) != len(columns) or not set(columns) <= set(contract.feature_cols):
        raise ValueError("PipelineSpec feature_cols contain duplicate or unapproved columns.")
    reserved = {"task", "target_col", "feature_cols", "execution_contract_id", "contract_id",
                "origin_col", "target_on_col", "available_on_col", "group_col", "history_feature_cols"}

    def check_parameters(value):
        if isinstance(value, dict):
            if reserved & value.keys():
                raise ValueError("Parameter maps cannot override execution contract fields.")
            for item in value.values():
                check_parameters(item)
        elif isinstance(value, list):
            for item in value:
                check_parameters(item)

    for parameters in (spec.params, spec.param_grid, spec.preprocessing, spec.postprocess_params, spec.postprocess_steps):
        check_parameters(parameters)
    validate_combination(contract.task, spec.estimator_id, spec.objective, spec.postprocess)
    options = spec.model_dump(exclude={"task", "target_col", "feature_cols"})
    options.update(task=contract.task, feature_cols=list(columns), seed=contract.seed)
    clocks = {name: getattr(contract, name) for name in
              ("origin_col", "available_on_col", "group_col")}
    clocks["target_on_col"] = contract.settlement_column
    split = dict(spec.split_options)
    if set(split) - {*clocks, "validation_fraction", "n_splits", "n_inner_folds", "selection_metric", "capacity"}:
        raise ValueError("Unsupported split_options or contract override.")
    for name, expected in clocks.items():
        if name in split and split[name] != expected:
            raise ValueError(f"split_options cannot override contract {name}.")
    options["split_options"] = {**{key: value for key, value in clocks.items() if value}, **split}
    for name in ('n_inner_folds', 'n_splits', 'capacity'):
        if name in split and (type(split[name]) is not int or split[name] < 1):
            raise ValueError(f'{name} must be a positive integer.')
    derived = set()
    if spec.history_config is not None:
        if contract.history_feature_cols is None or not contract.origin_col or not contract.settlement_column:
            raise ValueError("History requires an execution contract with approved history and clocks.")
        history = dict(spec.history_config)
        fixed = {**clocks, "target_col": contract.target_col, "feature_available_on": contract.feature_available_on,
                 "rolling_observed": history.get('rolling_observed', True)}
        if type(fixed['rolling_observed']) is not bool:
            raise ValueError('rolling_observed must be boolean.')
        if set(history) - {*fixed, "history_feature_cols", "lags", "windows", "same_weekday_windows", "stats", "same_weekday_stats"}:
            raise ValueError("Unsupported history_config or contract override.")
        for name, expected in fixed.items():
            if name == "feature_available_on" and name in history:
                provided = history[name]
                if not isinstance(provided, dict) or any(expected.get(k) != v for k, v in provided.items()):
                    raise ValueError(f"history_config cannot override contract {name}.")
            elif name in history and history[name] != expected:
                raise ValueError(f"history_config cannot override contract {name}.")
        features = history.get("history_feature_cols", contract.history_feature_cols)
        if not isinstance(features, list) or not set(features) <= set(contract.history_feature_cols):
            raise ValueError("History contains unapproved columns.")
        for name in ("lags", "windows", "same_weekday_windows"):
            if name in history and (not isinstance(history[name], list)
                    or any(type(size) is not int or size <= 0 for size in history[name])):
                raise ValueError("History windows must contain positive integers.")
        options["history_config"] = {**history, **fixed, "history_feature_cols": features}
        for name, allowed in [('stats', {'mean', 'median', 'std', 'min', 'max', 'ewma', 'trend'}),
                              ('same_weekday_stats', {'mean', 'median', 'std'})]:
            selected = history.get(name, ['mean'])
            if not isinstance(selected, list) or any(not isinstance(item, str) for item in selected) or not set(selected) <= allowed or len(set(selected)) != len(selected):
                raise ValueError('Unsupported or duplicate history statistics.')
        for column in dict.fromkeys([contract.target_col, *features]):
            derived.update(f'{column}_lag_{n}' for n in history.get('lags', [1, 7]))
            derived.update(f'{column}_rolling_{stat}_{n}' for n in history.get('windows', [7, 28])
                           for stat in history.get('stats', ['mean']))
            derived.update(f'{column}_same_weekday_{stat}_{n}' for n in history.get('same_weekday_windows', [4])
                           for stat in history.get('same_weekday_stats', ['mean']))
    if spec.anchor_col is not None and (spec.anchor_col == contract.target_col or spec.anchor_col not in set(contract.feature_cols) | derived):
        raise ValueError('anchor_col must be an approved feature or configured history feature.')
    # No candidate-created estimators are fitted or candidate code executed here.
    ModularPipeline(**options)
    return options
