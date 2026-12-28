"""Synthetic resource-bound and identity checks; no real data, role or score."""
import os
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from harness import assessment_host, assessment_worker, studio, studio_lifecycle, studio_worker
from harness._artifact_io import sha256
from harness.contracts.common import canonical_sha256
from harness.model_lab.declarative_dev_evidence import measured_dev_rows
from harness.model_lab.declarative_limits import MAX_FEATURES, MAX_ROWS
from harness.reporting.customer_report import DeclarativeDevMeasurement
from test_assessment_host import _fixture
from test_studio_assessment_admission import _body, _register, _start_client, _stores


def _invented(rows, cols):
    header = ",".join(f"v{i}" for i in range(cols)).encode()
    return header + b"\n" + (b"0," * (cols - 1) + b"1\n") * rows


def test_large_narrow_csv_studio_claim_and_worker_admission(tmp_path, monkeypatch):
    # Cross *both* old thresholds. No estimator or evaluator is invoked.
    count = 20_037
    raw = b"x,result\n" + (b"0." + b"0" * 840 + b"1,2\n") * count
    assert len(raw) > 16 * 1024**2
    registry, receipt, custody = _stores(tmp_path)
    monkeypatch.setattr(studio.RunSupervisor, "watch", lambda *args: None)
    observations = []

    def admission_only(*, project, claim, session):
        data = (project / "input.csv").read_bytes()
        output = project / "run"
        output.mkdir()
        part = assessment_worker._reserve_development_admission(data, output, claim)
        observations.append((part.metadata, part.holdout_path, part.development_path.read_bytes() == data))
        return 0

    def launch(folder, claim, generation):
        studio_lifecycle.register(folder, os.getpid(), generation, assessment=True)
        assert studio_worker.run_assessment_studio_worker(
            folder, claim, generation, run_assessment=admission_only) == 0
        return SimpleNamespace(pid=os.getpid(), wait=lambda: None)

    with _start_client(tmp_path, monkeypatch, registry=registry, launcher=launch) as client:
        assert client.post("/api/session", headers={"X-Launch": "launch-code"}).is_success
        reply = client.post("/api/upload", files={"file": ("invented.csv", raw, "text/csv")})
        assert reply.is_success, reply.text
        ident = reply.json()["id"]
        draft = tmp_path / "projects" / ".drafts" / ident
        staged = (draft / "input.csv").read_bytes()
        handle = _register(registry, receipt, custody, ident, staged)
        response = client.post("/api/projects", json=_body(ident, handle))
        assert response.is_success, response.text
        assert registry.public_status(handle)["status"] == "claimed"
        assert response.json()["official_evaluation_authorized"] is False
        assert response.json()["evaluation_attempt"] is None
        assert not draft.exists()
    (meta, holdout_path, same), = observations
    assert same and holdout_path is None
    assert meta["development_rows"] == count and meta["holdout_rows"] is None
    assert meta["development_sha256"] == sha256(staged)


@pytest.mark.parametrize("rows,cols", [(50_001, 2), (20_001, 50)])
def test_admission_rejects_excess_before_claim_commit(tmp_path, rows, cols):
    registry, _, registration, params = _fixture(tmp_path)
    raw = _invented(rows, cols)
    registration.update(upload_sha256=sha256(raw), development_sha256=sha256(raw))
    handle = registry.register(**registration)["handle"]
    with pytest.raises(ValueError):
        registry.claim(handle, **{**params, "development_bytes": raw, "upload_bytes": raw})
    assert registry.public_status(handle)["status"] == "registered"


def test_ordinary_upload_above_assessment_bounds_keeps_legacy_contract(tmp_path, monkeypatch):
    count = MAX_ROWS + 1
    raw = _invented(count, 2)
    with _start_client(tmp_path, monkeypatch) as client:
        assert client.post("/api/session", headers={"X-Launch": "launch-code"}).is_success
        response = client.post("/api/upload", files={"file": ("invented.csv", raw, "text/csv")})
        assert response.is_success, response.text
        ident = response.json()["id"]
        profile = studio.read_json(tmp_path / "projects/.drafts" / ident / "profile.json")
        assert profile["rows"] == count


def test_only_exact_registered_development_is_preflighted(tmp_path, monkeypatch):
    registry, _, registration, params = _fixture(tmp_path, different_development=True)
    handle = registry.register(**registration)["handle"]
    actual = assessment_host.validate_csv_bounds
    observed = []
    def probe(raw, **kwargs):
        observed.append(raw)
        return actual(raw, **kwargs)
    monkeypatch.setattr(assessment_host, "validate_csv_bounds", probe)
    with pytest.raises(ValueError, match="exact authorized"):
        registry.claim(handle, **{**params, "development_bytes": b"not authorized"})
    assert observed == []
    registry.claim(handle, **params)
    assert observed == [params["development_bytes"]]


def _display_state(row_count):
    spec = {"estimator_id": "linear_regularized", "feature_cols": ["invented"], "params": {}}
    binding = {key: "a" * 64 for key in ("development", "contract", "recipe", "engine")}
    receipt = {key + "_sha256": value for key, value in binding.items()}
    receipt.update(spec_sha256=canonical_sha256(spec))
    value = dict(status="DEV_SEARCH_MEASURED", execution_kind="trusted_declarative_dev",
                 official_evaluation=False, estimator_id=spec["estimator_id"], metric_id="mae",
                 minimize=True, fold_count=2, fold_scores=[1.5, 0.5], search_rows=row_count,
                 mean_score=1., worst_score=1.5)
    entry = dict(experiment_id="decl-" + canonical_sha256(receipt)[:24], evaluation_status="completed",
                 measurement=value, binding=receipt, experiment=spec, measurement_sha256=canonical_sha256(value))
    return {"execution_kind": "trusted_declarative_dev", "declarative_measurements": [entry], "binding": binding}


def test_verified_dev_measurements_match_report_bounds_and_keep_receipts():
    state = _display_state(MAX_ROWS)
    row, = measured_dev_rows(state)
    parsed = DeclarativeDevMeasurement.model_validate(row)
    assert parsed.search_rows == MAX_ROWS
    assert not measured_dev_rows(_display_state(MAX_ROWS + 1))
    with pytest.raises(ValidationError):
        DeclarativeDevMeasurement.model_validate({**row, "search_rows": MAX_ROWS + 1})
    with pytest.raises(ValidationError):
        DeclarativeDevMeasurement.model_validate({**row, "feature_count": MAX_FEATURES + 1})
    state["declarative_measurements"][0]["measurement"]["search_rows"] -= 1
    assert measured_dev_rows(state) == []
