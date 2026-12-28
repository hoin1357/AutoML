"""App-owned static snapshot separation (invented data only)."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from harness.contracts.common import canonical_sha256
from harness.model_lab._referee_data import parse_recipe, prepare_frame
from harness.model_lab.declarative_partition import materialize_static_dev_partitions
from harness.model_lab.declarative_frozen import FrozenTrainingBinding, fit_frozen, read_frozen_manifest, predict_frozen
from harness.model_lab import referee


def _sha(value):
    return sha256(value).hexdigest()


def _source(mode):
    i = np.arange(150)
    table = pd.DataFrame({"x": i % 17, "y": i % 3, "row_id": [f"r-{x}" for x in i],
                          "group": [f"g-{x//5}" for x in i]})
    document = {"task": "multiclass", "target_col": "y", "feature_cols": ["x"], "row_id_col": "row_id",
                "split_mode": mode, "n_splits": 3,"seed": 42,"confirmation_fraction": .2,
                "holdout_sha256": "a"*64}
    if mode == "group_kfold":
        document["group_col"] = "group"
    return table.to_csv(index=False).encode(), document


@pytest.mark.parametrize("mode", ["kfold", "stratified_kfold", "group_kfold"])
def test_exact_stock_search_membership_partition_and_fit(mode):
    source, document = _source(mode)
    recipe = parse_recipe(document)
    result = materialize_static_dev_partitions(source, json.dumps(document).encode(),
        expected_development_sha256=_sha(source), expected_recipe_sha256=canonical_sha256(document))
    train = prepare_frame(result.training_csv, recipe)
    confirmation = prepare_frame(result.confirmation_csv, recipe)
    assert train.equals(prepare_frame(source, recipe, search_only=True).reset_index(drop=True))
    assert not set(train.row_id) & set(confirmation.row_id)
    assert len(train) + len(confirmation) == 150
    if mode == "group_kfold":
        assert not set(train.group) & set(confirmation.group)
    assert result.receipt["training_sha256"] == _sha(result.training_csv)
    assert result.receipt["confirmation_sha256"] == _sha(result.confirmation_csv)
    assert result.receipt["official_holdout_read"] is result.receipt["scored"] is False
    spec = {"estimator_id": "hist_gbdt", "objective": "logloss", "feature_cols": ["x"], "params": {"max_iter": 3}}
    binding = FrozenTrainingBinding(result.receipt["source_sha256"], result.receipt["training_sha256"],
        result.receipt["recipe_sha256"], referee._engine_digest(), canonical_sha256(spec), _sha(b"fixture choice"),
        result.receipt["class_order_sha256"])
    artifact = fit_frozen(json.dumps({"action":"submit_candidate","experiment":spec}).encode(), result.training_csv,
                         json.dumps(document).encode(), binding)
    assert read_frozen_manifest(artifact, _sha(artifact), binding)["training_rows"] == len(train)
    # Predictor receives feature-only rows, no labels or data path.
    assert predict_frozen(artifact, _sha(artifact), binding, b"x\n0\n1\n").shape == (2,3)


def test_wrong_identity_or_official_input_refused_prior_to_partition():
    source, document = _source("kfold")
    for changed in ({"expected_development_sha256":"b"*64}, {"expected_recipe_sha256":"b"*64}):
        args={"expected_development_sha256":_sha(source),"expected_recipe_sha256":canonical_sha256(document)} | changed
        with pytest.raises(ValueError):
            materialize_static_dev_partitions(source,json.dumps(document).encode(),**args)
    doc = {**document,"holdout_sha256":_sha(source)}
    with pytest.raises(ValueError):
        materialize_static_dev_partitions(source,json.dumps(doc).encode(),expected_development_sha256=_sha(source),expected_recipe_sha256=canonical_sha256(doc))
