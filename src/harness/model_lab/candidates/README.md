# Candidate design turns

Submit a Python module with `source_code` and `action="submit_candidate"`.
Use `screen_candidate` to run the same code in a quick Search screen. Both
actions accept optional `family_id`, `required_libraries`, and design notes.
The controller binds the turn to the active `execution_contract_id` and
supplies `schema_version` when omitted. The schema limits each action to its
own payload fields.

```python
from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate, save_bundle

turn = CandidateDesignTurn(
    action="submit_candidate",
    family_id="hist_gbdt",
    source_code="""
from mlkit import ModularPipeline, predict_modular_pipeline


def fit(train_df, target_col, context):
    columns = [column for column in context["feature_cols"] if column in train_df]
    pipeline = ModularPipeline(context["task"], columns, estimator_id="hist_gbdt")
    return pipeline.fit(train_df, target_col, context)


def predict(eval_df, model_state, context):
    return predict_modular_pipeline(eval_df, model_state, context)
""",
)
bundle = assemble_candidate(turn, contract)
save_bundle(bundle, "candidate-output")
```

Candidate code may combine tools from `mlkit` and approved libraries. Use
`import mlkit` or import named tools as in the example. Return serializable
model state from `fit` and finite predictions for every evaluation row from
`predict`. The generated entrypoints check the contract context and limit the
columns passed to the candidate. Existing compose, patch, and custom turns
remain supported in saved runs and local replay.

Other actions run through the controller.

- `explore_workspace` accepts the `workspace` operation.
- `inspect_component` accepts `component_ids` and `inspect_candidate` accepts `bundle_ids`.
- `request_library` requires `package_name`, `import_name`, `reason`, and `expected_gain`.
- `needs_enrichment` requires `missing_signals` and `reason`.
- `stop_and_promote` requires `reason` and `recommended_bundle_id`.
- `deploy_rule` proposes a rule deployment and accepts an optional `reason`.

A library request or `required_libraries` entry never installs a package or
grants access. The host explicitly supplies `extra_allowed_modules` to assembly
and kitchen execution, including frozen replay. Names must
be public top-level identifiers and must not refer to blocked modules, harness
packages, private names, or additional standard-library modules. Installing and
reviewing third-party packages remains host work. Static validation complements
the kitchen OS sandbox; local execution in tests does not verify isolation.

`candidate_pipeline.py` is hashed as exact UTF-8 bytes. `bundle_manifest.json`
contains the hash and metadata; `load_bundle` rechecks the source hash without
executing code. This detects changed source, not malicious replacement of both
files. Manifest approvals are provenance, not a new authorization to execute.
