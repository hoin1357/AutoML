"""Opt-in Studio worker path, with fixture authority and guarded transport double."""
from dataclasses import asdict, replace
from io import BytesIO
import json
import os
from pathlib import Path
import pickle
import struct
from threading import Lock
from unittest.mock import patch

import numpy as np
import pytest

from harness import studio_lifecycle, studio_worker
from harness.contracts.common import canonical_sha256
from harness.model_lab import development_cv as cv, kitchen
from harness.model_lab.runtime.common import SCREEN_FAST
from harness.studio_development_cv_bridge import SyntheticDevelopmentCVBinding, SyntheticDevelopmentCVJob
from test_development_cv import example, _MEAN, _OFFSET, _ROWS


_OWNER = "4" * 64
_GENERATION = "5" * 32
_PROJECT = "6" * 32
_PURPOSE = "synthetic_development_cv_v1"


class _FixtureHost:
    def __init__(self, binding, data):
        self.binding = binding
        self.data = data
        self._lock = Lock()
        self.active = True
        self.spent = False

    def check_active(self, binding):
        with self._lock:
            return binding == self.binding and self.active

    def consume(self, binding):
        with self._lock:
            if binding != self.binding or not self.active or self.spent:
                raise PermissionError("fixture_not_authorized")
            self.spent = True
            return self.data

    def invalidate(self):
        with self._lock:
            self.active = False


def _setup(tmp_path, *, timeout_seconds=9):
    project = tmp_path.resolve() / _PROJECT
    project.mkdir()
    build = studio_lifecycle.resume_contract()
    source = canonical_sha256({"contract": "studio-synthetic-development-cv-test-origin-v1",
                               "columns": ("x", "y"), "rows": _ROWS})
    plan = example().model_copy(update={"project_id": _PROJECT, "build_sha256": build,
                                        "generation": int(_GENERATION, 16), "source_sha256": source,
                                        "timeout_seconds": timeout_seconds})
    binding = SyntheticDevelopmentCVBinding(project, _OWNER, _GENERATION, build, _PURPOSE,
                                             "accepted", plan.digest(), source, plan.view_sha256)
    host = _FixtureHost(binding, cv.ApprovedDevelopmentInput(
        plan.digest(), source, "development_only", _ROWS, (_OFFSET, _MEAN)))
    job = SyntheticDevelopmentCVJob(_OWNER, _GENERATION, "accepted", plan.digest(), plan, host)
    studio_lifecycle.save(project / "meta.json", {
        "id": _PROJECT, "purpose": _PURPOSE, "principal_sha256": _OWNER,
        "generation": _GENERATION, "resume_contract": build})
    studio_lifecycle.register(project, os.getpid(), _GENERATION)
    return project, job, host


def _settings():
    return {"generation": _GENERATION}


def _response(request, timeout, *, execution_profile):
    assert execution_profile == SCREEN_FAST and 0 < timeout <= 9
    with BytesIO(request) as stream:
        header = pickle.load(stream)
        batches = pickle.load(stream)
        assert not stream.read(1)
    train = header["train"]
    ((validation, _),) = batches
    assert header["mode"] == "fit"
    assert header["context"] == {"task": "regression"}
    assert tuple(train.columns) == ("x", "y") and tuple(validation.columns) == ("x",)
    assert set(train.x).isdisjoint(validation.x)
    assert tuple(train.index) == tuple(validation.index) == (0, 1, 2)
    assert header["source"] in (_OFFSET, _MEAN)
    predictions = (validation.x.to_numpy() + float((train.y - train.x).mean())
                   if header["source"] == _OFFSET else np.full(len(validation), float(train.y.mean())))
    body = json.dumps({"predictions": [predictions.tolist()]}).encode("utf-8")
    return struct.pack("!Q", len(body)) + body


def test_omitting_private_arg_keeps_ordinary_worker_dispatch():
    # Existing Dot branch is reached before it could create state, proving no default change.
    with patch.object(studio_worker, "read_json", return_value={}) as read:
        with patch.object(studio_worker, "_validate_dot_search", side_effect=ValueError("ordinary guard")) as guard:
            with pytest.raises(ValueError, match="ordinary guard"):
                studio_worker.run(Path("/unused"), {"provider": "ordinary"}, dot_transport=object())
    read.assert_called_once()
    guard.assert_called_once()


def test_untyped_job_cannot_start_any_worker():
    with patch.object(studio_worker, "run_pipeline") as pipeline, patch.object(kitchen, "run_worker") as worker:
        with pytest.raises(PermissionError, match="synthetic_cv_host_only"):
            studio_worker.run(Path("/unused"), _settings(), _synthetic_development_cv={"plan": {}})
    worker.assert_not_called()
    pipeline.assert_not_called()


def test_private_studio_worker_returns_only_ordered_measurements(tmp_path):
    project, job, host = _setup(tmp_path)
    with (patch.object(kitchen, "run_worker", side_effect=_response) as worker,
          patch.object(studio_worker, "run_pipeline") as pipeline, patch.object(studio_worker, "_transport") as transport):
        evidence = studio_worker.run(project, _settings(), _synthetic_development_cv=job)
        assert worker.call_count == 4
        with pytest.raises(PermissionError, match="fixture_not_authorized"):
            studio_worker.run(project, _settings(), _synthetic_development_cv=job)
    assert host.spent and worker.call_count == 4
    pipeline.assert_not_called()
    transport.assert_not_called()
    assert type(evidence) is cv.DevelopmentEvidence
    assert evidence.proposal_sha256 == job.accepted_plan_sha256
    assert set(asdict(evidence)) == {"proposal_sha256", "observations"}
    np.testing.assert_allclose([row.value for row in evidence.observations], [3, 3, 6, 6], rtol=0, atol=1.e-12)
    assert {p.name for p in project.iterdir()} == {"meta.json", "worker.json"}


def test_revoked_after_last_fit_never_returns_measured_evidence(tmp_path):
    project, job, host = _setup(tmp_path)
    calls = 0

    def response(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = _response(*args, **kwargs)
        if calls == 4:
            host.invalidate()
        return result

    with patch.object(kitchen, "run_worker", side_effect=response):
        with pytest.raises(PermissionError, match="synthetic_cv_context_unavailable"):
            studio_worker.run(project, _settings(), _synthetic_development_cv=job)
    assert host.spent and calls == 4
    assert {p.name for p in project.iterdir()} == {"meta.json", "worker.json"}


def test_old_or_other_project_inputs_never_consume_synthetic_permission(tmp_path):
    project, job, host = _setup(tmp_path)
    alien = job.plan.model_copy(update={"source_sha256": "9"*64})
    jobs = (replace(job, principal_sha256="9"*64), replace(job, accepted_plan_sha256="9"*64),
            replace(job, plan=alien, accepted_plan_sha256=alien.digest()))
    with patch.object(kitchen, "run_worker") as worker:
        for wrong in jobs:
            with pytest.raises(PermissionError):
                studio_worker.run(project, _settings(), _synthetic_development_cv=wrong)
        with pytest.raises(PermissionError):
            studio_worker.run(project, {**_settings(), "provider": "ordinary"}, _synthetic_development_cv=job)
        (project / "run").mkdir()
        with pytest.raises(PermissionError):
            studio_worker.run(project, _settings(), _synthetic_development_cv=job)
    assert not host.spent
    worker.assert_not_called()
