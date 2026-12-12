"""Compile candidate proposals without executing any candidate Python code."""

import ast
from collections.abc import Iterable
from pprint import pformat
import re

from harness.contracts.common import canonical_sha256

from ..design_package import ExecutionContract
from ..kitchen import validate_candidate, validate_extra_allowed_modules
from .bundle import CandidateBundle, source_sha256
from .contracts import CandidateDesignTurn, PipelineSpec
from .validation import validate_entrypoints, validate_pipeline_spec, validate_slot_signature


def _default_slots(options):
    return {
        "feature_transform": "def feature_transform(frame, context):\n    return pd.DataFrame(index=frame.index)\n",
        "estimator_factory": (
            "def estimator_factory(estimator_id, *, task, objective=None, seed=42, params=None):\n"
            "    return make_standard_estimator(estimator_id, task=task, objective=objective, seed=seed, params=params)\n"
        ),
        "objective": f"def objective(task, estimator_id, context):\n    return {options['objective']!r}\n",
        "target_transform": f"def target_transform(task, context):\n    return {options['target_transform']!r}\n",
        "postprocessor": "def postprocessor(prediction, postprocess_state, context):\n    return prediction\n",
    }


def _boundary(contract):
    """Keep execution authority outside the freely editable slot functions."""
    fixed = {name: getattr(contract, name) for name in (
        "task", "target_col", "feature_cols", "origin_col", "available_on_col", "group_col",
        "history_policy",
    )}
    fixed["target_on_col"] = contract.settlement_column
    fixed["capacity"] = contract.capacity or 1
    fixed["execution_contract_id"] = contract.contract_id
    metadata = [name for name in (contract.origin_col, contract.settlement_column, contract.available_on_col,
                                  contract.group_col, contract.row_id_col, *contract.feature_available_on.values()) if name]
    input_cols = list(dict.fromkeys([*contract.feature_cols, *metadata]))
    history_features = contract.history_feature_cols if contract.history_feature_cols is not None else contract.feature_cols
    history_cols = list(dict.fromkeys([*history_features, *metadata, contract.target_col]))
    return f'''
def _checked_context(context):
    checked = dict(context)
    fixed = {pformat(fixed, sort_dicts=False)}
    for name, expected in fixed.items():
        if name in checked and checked[name] != expected:
            raise ValueError("Execution contract override: " + name)
        checked[name] = expected
    if checked.get('history_df') is not None:
        if {contract.history_policy is None!r}:
            raise ValueError("Execution contract does not approve history access.")
        history = checked['history_df']
        checked['history_df'] = history[[col for col in {history_cols!r} if col in history]].copy()
    return checked


def fit(train_df, target_col, context):
    if target_col != {contract.target_col!r}:
        raise ValueError("Execution contract target_col mismatch.")
    checked = _checked_context(context)
    columns = [col for col in {input_cols!r} if col in train_df]
    return _candidate_fit(train_df[columns + [target_col]].copy(), target_col, checked)


def predict(eval_df, model_state, context):
    checked = _checked_context(context)
    columns = [col for col in {input_cols!r} if col in eval_df]
    return _candidate_predict(eval_df[columns].copy(), model_state, checked)
'''


def _compose_source(options, slots, contract):
    config = {key: value for key, value in options.items() if key not in {"objective", "target_transform"}}
    header = (
        '"""Assembled candidate: fixed contract, explicit replaceable slots."""\n\n'
        "import pandas as pd\n"
        "from harness.model_lab.components import ModularPipeline, make_standard_estimator\n\n\n"
    )
    body = f'''
def _candidate_fit(train_df, target_col, context):
    options = {pformat(config, sort_dicts=False)}
    pipeline = ModularPipeline(
        **options,
        objective=objective({contract.task!r}, {options['estimator_id']!r}, dict(context)),
        target_transform=target_transform({contract.task!r}, dict(context)),
        feature_hook=feature_transform,
        estimator_factory=estimator_factory,
        postprocess_hook=postprocessor,
    )
    return pipeline.fit(train_df, target_col, context)


def _candidate_predict(eval_df, model_state, context):
    pipeline = ModularPipeline(
        **model_state['config'],
        feature_hook=feature_transform,
        postprocess_hook=postprocessor,
    )
    return pipeline.predict(eval_df, model_state, context)
'''
    return header + "\n\n".join(code.rstrip() for code in slots.values()) + "\n\n" + body + _boundary(contract)


def _custom_source(source, contract):
    validate_entrypoints(source)
    tree = ast.parse(source)
    reserved = {"_candidate_fit", "_candidate_predict", "_checked_context"}
    if any((isinstance(node, ast.Name) and node.id in reserved)
           or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in reserved)
           for node in ast.walk(tree)):
        raise ValueError("Custom source uses a reserved assembly helper name.")
    # Rename only declarations; preserve the author's formatting and comments.
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {"fit", "predict"}:
            index = node.lineno - 1
            lines[index] = re.sub(r"^(def\s+)" + node.name + r"\b", r"\1_candidate_" + node.name, lines[index], count=1)
    return "".join(lines).rstrip() + "\n\n" + _boundary(contract)


def _source_components(source):
    """Record actual public component imports, including imports within patches."""
    from .._kitchen_sandbox import COMPONENT_EXPORTS

    exported = {name for names in COMPONENT_EXPORTS.values() for name in names}
    tree = ast.parse(source)
    modules = {"mlkit", "harness.model_lab.components"}
    kit_aliases = {
        alias.asname or alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names if alias.name in modules
    }
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module in modules or
                (node.module or "").startswith("harness.model_lab.components.")):
            found.update(alias.name for alias in node.names if alias.name in exported)
        elif (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
              and node.value.id in kit_aliases and node.attr in exported):
            found.add(node.attr)
    return sorted(found)


def assemble_candidate(turn: CandidateDesignTurn, contract: ExecutionContract, *,
                       parent_bundle: CandidateBundle | None = None,
                       extra_allowed_modules: Iterable[str] = ()) -> CandidateBundle:
    """Validate a Python submission with the active contract and import approvals."""
    approved = list(validate_extra_allowed_modules(extra_allowed_modules))
    turn = CandidateDesignTurn.model_validate(turn.model_dump(mode="json"))
    contract = ExecutionContract.model_validate(contract.model_dump(mode="json"))
    if turn.execution_contract_id is None:
        turn.execution_contract_id = contract.contract_id
    if turn.execution_contract_id != contract.contract_id:
        raise ValueError("Turn execution_contract_id does not match contract.")
    if turn.action not in {"submit_candidate", "screen_candidate"}:
        raise ValueError("Only submit_candidate or screen_candidate can be assembled.")
    contract_digest = canonical_sha256(contract.model_dump(mode="json"))
    design = {"turn": turn.model_dump(mode="json"), "contract_sha256": contract_digest}
    parent_id = None
    libraries = []
    if turn.source_code is not None or turn.implementation_kind == "custom":
        submitted_source = turn.source_code if turn.custom is None else turn.custom.source_code
        libraries = (turn.required_libraries or []) if turn.custom is None else turn.custom.required_libraries
        validate_candidate(submitted_source, extra_allowed_modules=approved)
        source = _custom_source(submitted_source, contract)
        family = turn.family_id or "custom"
    else:
        if turn.implementation_kind == "compose":
            spec = turn.compose
            options = validate_pipeline_spec(spec, contract)
            slots = _default_slots(options)
        else:
            if parent_bundle is None:
                raise ValueError("Patch requires parent_bundle.")
            parent = CandidateBundle.model_validate(parent_bundle.model_dump(mode="json"))
            submission = turn.patch
            if (parent.bundle_id != submission.parent_bundle_id
                    or parent.source_sha256 != submission.parent_source_sha256):
                raise ValueError("Patch parent_bundle_id or parent_source_sha256 mismatch.")
            if (parent.execution_contract_id != contract.contract_id
                    or parent.design.get("contract_sha256") != contract_digest):
                raise ValueError("Patch parent execution contract mismatch.")
            if parent.implementation_kind not in {"compose", "patch"}:
                raise ValueError("Patch requires an assembled parent with declared slots. Submit updated source for free modules.")
            spec = PipelineSpec.model_validate(parent.design["pipeline_spec"])
            options = validate_pipeline_spec(spec, contract)
            slots = dict(parent.design["slot_sources"])
            if set(slots) != set(_default_slots(options)):
                raise ValueError("Parent bundle has invalid slots.")
            for slot, code in slots.items():
                validate_slot_signature(slot, code)
            if _compose_source(options, slots, contract) != parent.source_code:
                raise ValueError("Parent source does not match its declared pipeline and slots.")
            for patch in submission.patches:
                validate_slot_signature(patch.slot, patch.source_code)
                slots[patch.slot] = patch.source_code
            parent_id = parent.bundle_id
        source = _compose_source(options, slots, contract)
        family = spec.estimator_id
        libraries = ["numpy", "pandas", "scikit-learn"]
        if family in {"lightgbm", "catboost", "xgboost"}:
            libraries.append(family)
        design.update(pipeline_spec=spec.model_dump(mode="json"), slot_sources=slots)
    validate_entrypoints(source)
    validate_candidate(source, extra_allowed_modules=approved)
    values = dict(execution_contract_id=contract.contract_id, implementation_kind=turn.implementation_kind or "custom",
                  family_id=family, parent_bundle_id=parent_id, source_code=source,
                  source_sha256=source_sha256(source), design=design, component_ids=_source_components(source),
                  extra_allowed_modules=approved, required_libraries=libraries)
    return CandidateBundle(bundle_id="candidate-" + canonical_sha256(values)[:24], **values)
