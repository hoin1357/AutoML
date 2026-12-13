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


_EMPTY_FEATURE = "def feature_transform(frame, context):\n    return pd.DataFrame(index=frame.index)\n"
_BOUNDARY_START = "\ndef _checked_context(context):\n"


def _default_slots(options):
    return {
        "feature_transform": _EMPTY_FEATURE,
        "estimator_factory": (
            "def estimator_factory(estimator_id, *, task, objective=None, seed=42, params=None):\n"
            "    return make_standard_estimator(estimator_id, task=task, objective=objective, seed=seed, params=params)\n"
        ),
        "objective": f"def objective(task, estimator_id, context):\n    return {options['objective']!r}\n",
        "target_transform": f"def target_transform(task, context):\n    return {options['target_transform']!r}\n",
        "postprocessor": "def postprocessor(prediction, postprocess_state, context):\n    return prediction\n",
    }


def _boundary(contract, *, custom=False):
    """Keep execution authority outside the freely editable slot functions."""
    fixed = {name: getattr(contract, name) for name in (
        "task", "target_col", "feature_cols", "origin_col", "available_on_col", "group_col",
        "history_policy",
    )}
    fixed["target_on_col"] = contract.settlement_column
    fixed["capacity"] = contract.capacity if contract.task == "binary" else contract.capacity or 1
    fixed["execution_contract_id"] = contract.contract_id
    metadata = [name for name in (contract.origin_col, contract.settlement_column, contract.available_on_col,
                                  contract.group_col, contract.row_id_col, *contract.feature_available_on.values()) if name]
    input_cols = list(dict.fromkeys([*contract.feature_cols, *metadata]))
    # Only authored fit functions can request an alternative training target.
    # Keep ordinary pipelines (including row-wise feature hooks) free of labels.
    labels = "[target_col]"
    if custom and contract.auxiliary_target_cols:
        fixed["auxiliary_target_cols"] = contract.auxiliary_target_cols
        labels = "[target_col, *checked['auxiliary_target_cols']]"
    history_features = contract.history_feature_cols if contract.history_feature_cols is not None else contract.feature_cols
    history_cols = list(dict.fromkeys([*history_features, *metadata, contract.target_col]))
    return _BOUNDARY_START + f'''    checked = dict(context)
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
    return _candidate_fit(train_df[columns + {labels}].copy(), target_col, checked)


def predict(eval_df, model_state, context):
    checked = _checked_context(context)
    columns = [col for col in {input_cols!r} if col in eval_df]
    return _candidate_predict(eval_df[columns].copy(), model_state, checked)
'''


def _compose_source(options, slots, contract):
    config = {key: value for key, value in options.items() if key not in {"objective", "target_transform"}}
    # A no-op feature hook would build a one-row DataFrame for every training and prediction row.
    hook = "None" if slots["feature_transform"] == _EMPTY_FEATURE else "feature_transform"
    header = (
        '"""Assembled candidate: fixed contract, explicit replaceable slots."""\n\n'
        "import numpy as np\n"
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
        feature_hook={hook},
        estimator_factory=estimator_factory,
        postprocess_hook=postprocessor,
    )
    return pipeline.fit(train_df, target_col, context)


def _candidate_predict(eval_df, model_state, context):
    pipeline = ModularPipeline(
        **model_state['config'],
        feature_hook={hook},
        postprocess_hook=postprocessor,
    )
    return pipeline.predict(eval_df, model_state, context)
'''
    return header + "\n\n".join(code.rstrip() for code in slots.values()) + "\n\n" + body + _boundary(contract)


def _rename_entrypoints(source, tree, names):
    # Rename only declarations; preserve the author's formatting and comments.
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            index = node.lineno - 1
            lines[index] = re.sub(r"^(def\s+)" + node.name + r"\b", r"\1" + names[node.name], lines[index], count=1)
    return "".join(lines)


def _custom_source(source, contract):
    validate_entrypoints(source)
    tree = ast.parse(source)
    reserved = {"_candidate_fit", "_candidate_predict", "_checked_context"}
    if any((isinstance(node, ast.Name) and node.id in reserved)
           or (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in reserved)
           for node in ast.walk(tree)):
        raise ValueError("Custom source uses a reserved assembly helper name.")
    body = _rename_entrypoints(source, tree, {"fit": "_candidate_fit", "predict": "_candidate_predict"})
    return body.rstrip() + "\n\n" + _boundary(contract, custom=True)


def editable_custom_source(source):
    """Recover only the authored module, including for a promoted screen or a prior edit."""
    body, marker, _ = source.rpartition("\n\n" + _BOUNDARY_START)
    if not marker:
        raise ValueError("Missing custom candidate boundary.")
    return _rename_entrypoints(body, ast.parse(body), {"_candidate_fit": "fit", "_candidate_predict": "predict"})


def _edit_custom_source(parent, edits, contract, approved):
    """Resolve every edit against the same original. Never edit the host's contract wrapper."""
    source = editable_custom_source(parent.source_code)
    if _custom_source(source, contract) != parent.source_code:
        raise ValueError("Custom parent does not match its execution contract.")
    if not isinstance(edits, list) or not edits:
        raise ValueError("Invalid source edits.")
    spans = []
    for pair in edits:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair):
            raise ValueError("Invalid source edits.")
        old, new = pair
        start = source.find(old)
        if not old.strip() or start < 0 or source.find(old, start + 1) >= 0:
            raise ValueError("Source edit requires a unique match.")
        spans.append((start, start + len(old), new))
    parts, offset = [], 0
    for start, end, replacement in sorted(spans):
        if start < offset:
            raise ValueError("Overlapping source edits.")
        parts.extend((source[offset:start], replacement))
        offset = end
    parts.append(source[offset:])
    revised = "".join(parts)
    validate_candidate(revised, extra_allowed_modules=approved)
    return _custom_source(revised, contract)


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
    # Run-level notes must not change the identity of a saved experiment.
    design = {"turn": turn.model_dump(mode="json", exclude={"research_note"}), "contract_sha256": contract_digest}
    experiment = dict(turn.experiment or {})
    parent_id = turn.patch.parent_bundle_id if turn.patch else experiment.pop("parent_bundle_id", None)
    parent = None
    if parent_id is not None:
        if parent_bundle is None:
            raise ValueError("Patch or experiment requires parent_bundle.")
        parent = CandidateBundle.model_validate(parent_bundle.model_dump(mode="json"))
        if (parent.bundle_id != parent_id
                or turn.patch and parent.source_sha256 != turn.patch.parent_source_sha256):
            raise ValueError("Patch parent_bundle_id or parent_source_sha256 mismatch.")
        if (parent.execution_contract_id != contract.contract_id
                or parent.design.get("contract_sha256") != contract_digest):
            raise ValueError("Patch parent execution contract mismatch.")
        if turn.experiment and parent_id != "candidate-" + canonical_sha256(
                parent.model_dump(mode="json", exclude={"bundle_id"}))[:24]:
            raise ValueError("Saved experiment does not match its bundle ID.")
    kind = turn.implementation_kind or "custom"
    libraries = []
    if turn.experiment and parent and parent.implementation_kind == "custom":
        source, family, libraries = parent.source_code, parent.family_id, parent.required_libraries
        if experiment:
            edits = experiment.pop("edits", None)
            family = experiment.pop("family_id", family)
            libraries = experiment.pop("required_libraries", libraries)
            if experiment or not isinstance(family, str) or not 1 <= len(family) <= 128:
                raise ValueError("Invalid source edits.")
            source = _edit_custom_source(parent, edits, contract, approved)
    elif turn.source_code is not None or turn.implementation_kind == "custom":
        submitted_source = turn.source_code if turn.custom is None else turn.custom.source_code
        libraries = (turn.required_libraries or []) if turn.custom is None else turn.custom.required_libraries
        validate_candidate(submitted_source, extra_allowed_modules=approved)
        source = _custom_source(submitted_source, contract)
        family = turn.family_id or "custom"
    else:
        if turn.experiment:
            kind = "compose"
        feature = experiment.pop("feature_transform", None)
        if "remove_features" in experiment:
            removed = experiment.pop("remove_features")
            base = (parent.design["pipeline_spec"].get("feature_cols") if parent else None) or contract.feature_cols
            if ("feature_cols" in experiment or not isinstance(removed, list) or not removed
                    or any(not isinstance(name, str) or name not in base for name in removed)
                    or len(removed) != len(set(removed))):
                raise ValueError("Choose feature_cols or remove_features naming current direct inputs.")
            experiment["feature_cols"] = [name for name in base if name not in removed]
        if parent is None:
            spec = turn.compose or PipelineSpec.model_validate(experiment)
            options = validate_pipeline_spec(spec, contract)
            slots = _default_slots(options)
        else:
            if parent.implementation_kind not in {"compose", "patch"}:
                raise ValueError("Patch requires an assembled parent with declared slots. Submit updated source for free modules.")
            spec = PipelineSpec.model_validate(parent.design["pipeline_spec"])
            options = validate_pipeline_spec(spec, contract)
            slots = dict(parent.design["slot_sources"])
            if set(slots) != set(_default_slots(options)):
                raise ValueError("Parent bundle has invalid slots.")
            for slot, code in slots.items():
                validate_slot_signature(slot, code)
            expected = _compose_source(options, slots, contract)
            # Saved experiments before the NumPy binding have the same slots and boundary.
            if parent.source_code not in (expected, expected.replace("import numpy as np\n", "", 1)):
                raise ValueError("Parent source does not match its declared pipeline and slots.")
            if experiment:
                if isinstance(experiment.get("params"), dict):
                    experiment["params"] = {**spec.params, **experiment["params"]}
                spec = PipelineSpec.model_validate({**spec.model_dump(), **experiment})
                options = validate_pipeline_spec(spec, contract)
                for name in ("objective", "target_transform"):
                    if name in experiment:
                        slots[name] = _default_slots(options)[name]
        if feature is not None:
            if not isinstance(feature, str) or len(feature) > 32768:
                raise ValueError("Expected a feature_transform function of at most 32768 characters.")
            validate_slot_signature("feature_transform", feature)
            slots["feature_transform"] = feature
        if turn.patch:
            for patch in turn.patch.patches:
                validate_slot_signature(patch.slot, patch.source_code)
                slots[patch.slot] = patch.source_code
        source = _compose_source(options, slots, contract)
        family = spec.estimator_id
        libraries = ["numpy", "pandas", "scikit-learn"]
        if family in {"lightgbm", "catboost", "xgboost"}:
            libraries.append(family)
        design.update(pipeline_spec=spec.model_dump(mode="json"), slot_sources=slots)
    validate_entrypoints(source)
    validate_candidate(source, extra_allowed_modules=approved)
    values = dict(execution_contract_id=contract.contract_id, implementation_kind=kind,
                  family_id=family, parent_bundle_id=parent_id, source_code=source,
                  source_sha256=source_sha256(source), design=design, component_ids=_source_components(source),
                  extra_allowed_modules=approved, required_libraries=libraries)
    return CandidateBundle(bundle_id="candidate-" + canonical_sha256(values)[:24], **values)
