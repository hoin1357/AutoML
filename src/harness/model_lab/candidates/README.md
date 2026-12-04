# Candidate design turns

`CandidateDesignTurn` extends `DesignAction` with `schema_version`,
`execution_contract_id`, `hypothesis`, `target_weakness`, and `expected_gain_note`.
All DTOs forbid extra fields. Action-specific fields are mutually exclusive;
both Pydantic validation and the committed JSON Schema express these rules.

```python
from harness.model_lab.candidates import CandidateDesignTurn, assemble_candidate, save_bundle

turn = CandidateDesignTurn(
    execution_contract_id=contract.contract_id,
    hypothesis="A nonlinear model captures peak demand",
    target_weakness="Peak underprediction",
    expected_gain_note="Compare on the approved development folds",
    action="submit_candidate",
    implementation_kind="compose",
    compose={
        "estimator_id": "hist_gbdt",
        "param_grid": [{"max_leaf_nodes": 15}, {"max_leaf_nodes": 31}],
        "target_transform": "log1p",
        "postprocess": "residual_median",
    },
)
bundle = assemble_candidate(turn, contract)
save_bundle(bundle, "candidate-output")
```

- **compose** uses `compose: PipelineSpec`. It supports the five standard
  estimators, approved feature subsets, preprocessing, concrete hyperparameter
  trials, target transforms, calibration, and contract-bound history windows.
- **patch** uses `patch: PatchSubmission`, containing `parent_bundle_id`,
  `parent_source_sha256`, and `patches: [{slot, source_code}]`. Parents must be
  generated compose/patch bundles. The source and design must still agree.
  Each patch contains exactly one function; imports belong inside that function.
- **custom** uses `custom: CustomSubmission`, containing `reason`, `source_code`,
  and `required_libraries`. Define `fit(train_df, target_col, context)` and
  `predict(eval_df, model_state, context)`. Public components and approved ML
  libraries may be freely combined, including multi-stage models. A generated
  boundary checks contract context and limits the provided frame columns.

Patch signatures:

```python
def feature_transform(frame, context): ...  # extra one-row DataFrame
def estimator_factory(estimator_id, *, task, objective=None, seed=42, params=None): ...
def objective(task, estimator_id, context): ...  # supported objective name
def target_transform(task, context): ...  # identity / log1p / anchor_residual
def postprocessor(prediction, postprocess_state, context): ...  # same shape
```

Objective and target slots choose the built-in semantics so inner tuning,
calibration, and inverse transforms stay consistent. Use a custom submission
for arbitrary loss implementations or forward/inverse transform algorithms.
Model state contains fitted estimators and data; hooks are supplied again from
the bundle source on replay, never serialized into the composed state.

Other actions describe host work; `assemble_candidate` rejects them:

- `inspect_component`: `component_ids`; the host can use the existing
  `components.inspect_component` API to return actual component sources.
- `request_library`: `package_name`, `import_name`, `reason`, `expected_gain`.
- `needs_enrichment`: `missing_signals`, `reason`.
- `stop_and_promote`: `reason`, `recommended_bundle_id`.

A library request or `required_libraries` entry never installs a package or
grants access. The host explicitly supplies `extra_allowed_modules` to assembly
and kitchen execution, including frozen replay and every new patch. Names must
be public top-level identifiers and must not refer to blocked modules, harness
packages, private names, or additional standard-library modules. Installing and
reviewing third-party packages remains host work. Static validation complements
the kitchen OS sandbox; local execution in tests does not verify isolation.

`candidate_pipeline.py` is hashed as exact UTF-8 bytes. `bundle_manifest.json`
contains the hash and metadata; `load_bundle` rechecks the source hash without
executing code. This detects changed source, not malicious replacement of both
files. Manifest approvals are provenance, not a new authorization to execute.
