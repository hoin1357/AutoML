# Candidate design turns

Use `screen_candidate` for a quick Search screen and `submit_candidate` for
full Search. Both actions accept either an `experiment` or Python `source_code`.
The provider sends `experiment` as a JSON-encoded string. Python callers may
pass the decoded dict directly.

```python
from harness.model_lab.candidates import CandidateDesignTurn

trial = CandidateDesignTurn(action="screen_candidate", experiment={
    "estimator_id": "lightgbm", "params": {"learning_rate": 0.1}
})
# After screening, use the bundle ID from feedback in this same run.
revision = CandidateDesignTurn(action="submit_candidate", experiment={
    "parent_bundle_id": screened_id, "params": {"learning_rate": 0.03}
})
```

Omit all but `parent_bundle_id` to evaluate the exact saved source, including
free Python candidates. For an assembled pipeline, `params` merges by key and
other `PipelineSpec` fields replace prior settings. An optional `feature_transform`
contains one Python function `feature_transform(frame, context)` that returns a
one-row DataFrame of new columns. The host checks the execution contract, the
parent digest and current import approvals again for each candidate.
Use `remove_features` instead of `feature_cols` to drop named direct inputs
from a parent or the approved list. Check derived features and history
separately if they also use those inputs.

To compare independent candidates on the same screen or full Search folds,
send one controller turn with an explicit list. Shared settings are optional.
Each item overrides fields and merges `params` by key. The list can include
`parent_bundle_id` revisions. A single candidate's `param_grid` still tunes
inside its training folds.

For free Python candidates, use `edits` to test small changes without sending
the module again. Each pair replaces one unique string in the original authored
module. Matches must be disjoint. An edited experiment inherits `family_id`
and `required_libraries` unless it specifies replacements in the experiment
object. The host rebuilds the fixed contract wrapper, validates the entire
result and saves a separate candidate.

```python
trial = CandidateDesignTurn(action="screen_candidate", experiment={
    "shared": {"parent_bundle_id": custom_id},
    "experiments": [
        {"edits": [["depth=6", "depth=7"]]},
        {"edits": [["depth=6", "depth=5"], ["iterations=800", "iterations=900"]]},
    ],
})
```

```python
trial = CandidateDesignTurn(action="screen_candidate", experiment={
    "shared": {"params": {"learning_rate": 0.05}},
    "experiments": [
        {"estimator_id": "hist_gbdt", "params": {"max_iter": 50}},
        {"estimator_id": "lightgbm", "params": {"num_leaves": 15}},
    ],
}, research_note="Compare tree families before testing additional features.")
```

`last_batch.results` returns one-based indices, bundle IDs, status and scores.
Duplicate sources reuse the prior result at that evaluation level. Each new
turn may replace the run's `research_note` (up to 1200 characters). A null
note keeps the previous text. `budget_signal.likely_last_turn` estimates when
another similar turn might no longer fit.

Full Python modules can supply `family_id` and `required_libraries`.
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
