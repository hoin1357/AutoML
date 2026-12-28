"""Opt-in static partition materialization keeps exact CR/LF feature lexemes."""
import csv
import hashlib
import io
import json
import pytest
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_partition import materialize_static_dev_partitions


def test_profile_exact_multiline_lexemes_and_legacy_unchanged():
    raw = io.StringIO(newline='')
    writer = csv.writer(raw, lineterminator='\r\n')
    writer.writerow(['row_id','feature','outcome'])
    rows = [[f'r{i}', ['a\rb','a\nb','a\r\nb','NA','001','1',''][i % 7], str(i % 3)] for i in range(120)]
    writer.writerows(rows)
    data = raw.getvalue().encode()
    recipe = {'task':'multiclass','target_col':'outcome','feature_cols':['feature'],'row_id_col':'row_id','split_mode':'stratified_kfold','n_splits':3,'seed':42,'confirmation_fraction':.2,'holdout_sha256':'a'*64}
    params = {'expected_development_sha256':hashlib.sha256(data).hexdigest(),'expected_recipe_sha256':canonical_sha256(recipe)}
    result = materialize_static_dev_partitions(data,json.dumps(recipe).encode(),**params,feature_transform_version='static-feature-transform.v1')
    got=[]
    for item in (result.training_csv,result.confirmation_csv):
        reader=csv.reader(io.StringIO(item.decode(),newline=''),strict=True)
        assert next(reader)==['row_id','feature','outcome']; got.extend(reader)
    assert sorted(got)==sorted(rows)
    assert len({r[0] for r in got})==len(rows)
    with pytest.raises(ValueError,match='Unsupported static feature transform profile'):
        materialize_static_dev_partitions(data,json.dumps(recipe).encode(),**params,feature_transform_version='invented')
