"""Test-only approval for an app-authored, deterministically answered proposal.

No live prompts/replies, production authority, provider probe, holdout, or report.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from hashlib import sha256
import json
import os
import pickle
import struct
from threading import Lock
from time import monotonic, sleep
from uuid import uuid4

import pytest

from harness import studio_lifecycle, studio_worker
from harness.broker import dot_assisted_transport as relay
from harness.contracts.common import canonical_sha256
from harness.model_lab import development_cv as cv, kitchen
from harness.model_lab.candidates.bundle import source_sha256
from harness.model_lab.runtime.common import SCREEN_FAST
from harness.studio_development_cv_bridge import SyntheticDevelopmentCVBinding, SyntheticDevelopmentCVJob
from harness.studio_development_cv_role import (
    DevelopmentPreviewBinding, DevelopmentPreviewOptions, DevelopmentPreviewResult, request_development_preview,
)
from test_development_cv import _MEAN

_COLS = ("x1", "x2", "y")
_ROWS = tuple((i, (i % 3)**2, 3*i + 2*(i % 3)**2 + 1) for i in range(6))
_VIEW = cv.development_view_sha256(_COLS, _ROWS)
_SOURCE = canonical_sha256({
    "contract": "studio-synthetic-two-input-qa-origin-v1", "columns": _COLS, "rows": _ROWS,
})
_LINEAR = """def fit(train_df, target_col, context):
    return float((train_df[target_col] - train_df['x1'] - 2*train_df['x2']).mean())

def predict(eval_df, model_state, context):
    return eval_df['x1'].to_numpy() + 2*eval_df['x2'].to_numpy() + model_state
"""
_INPUTS = {"f01": "x1", "f02": "x2"}
_CANDIDATES = {"c01": _MEAN, "c02": _LINEAR}
_LAYOUTS = {"v01": (
    cv.DevelopmentFold(fold_id="first", train=(5, 3, 4), validation=(2, 0, 1)),
    cv.DevelopmentFold(fold_id="second", train=(1, 2, 0), validation=(4, 5, 3)),
)}
_CATALOG = DevelopmentPreviewOptions(scope="synthetic_development_cv_preview", task="regression",
    inputs=list(_INPUTS), candidates=[{"alias": "c01", "family": "constant"}, {"alias": "c02", "family": "linear"}],
    layouts=[{"alias": "v01", "folds": 2}], metrics=["mae", "rmse"], timeouts_seconds=[20, 40])
_FIXTURE = {"inputs": ["f01", "f02"], "candidates": ["c01", "c02"], "layout": "v01",
            "metric": "mae", "timeout_seconds": 20}
_PURPOSE = "synthetic_development_cv_v1"
_POLICY = "synthetic_qa_policy_v1_never_human"
_PRINCIPAL = canonical_sha256({"origin": _POLICY})


class _QAPolicy:
    """Test process only; consumes one already bound synthetic permission."""

    def __init__(self, binding, allowed_input):
        self.binding, self._allowed_input = binding, allowed_input
        self._lock = Lock()
        self.active, self.consumed = True, 0

    def check_active(self, binding):
        with self._lock:
            return self.active and self.binding == binding

    def consume(self, binding):
        with self._lock:
            if self.binding != binding or not self.active or self.consumed:
                raise PermissionError("qa_join_permission_unavailable")
            self.consumed += 1
            return self._allowed_input


def _mapping():
    return canonical_sha256({
        "policy": _POLICY, "source": _SOURCE, "view": _VIEW, "purpose": _PURPOSE,
        "options": _CATALOG.model_dump(mode="json"), "inputs": tuple(_INPUTS.items()),
        "candidates": [(alias, source_sha256(body)) for alias, body in _CANDIDATES.items()],
        "layouts": [(alias, [fold.model_dump(mode="json") for fold in folds]) for alias, folds in _LAYOUTS.items()],
    })


def _private(path):
    if os.name == "nt":
        with relay.dot_windows_private.private_directory(path, create=True):
            pass
    else:
        path.mkdir(mode=0o700)
    return path


def _proposal(tmp_path, *, action="propose", unlisted_option=False):
    project = _private(tmp_path.resolve() / uuid4().hex)
    # Distinct siblings: proposal mailbox cannot hydrate worker state or execution grant.
    mailbox = _private(tmp_path.resolve() / "preview")
    generation = uuid4().hex
    binding = DevelopmentPreviewBinding(project=project.name, generation=int(generation, 16),
        build_sha256=studio_lifecycle.resume_contract(), binding_sha256=_mapping(), model=relay.MODEL,
        effort=relay.EFFORT)
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(request_development_preview, mailbox, options=_CATALOG,
                              binding=binding, current_binding=lambda: binding, max_seconds=40)
        end = monotonic() + 15
        pending = None
        while monotonic() < end and not running.done():
            try:
                pending = relay.pending(mailbox)
            except FileNotFoundError:
                pass
            if pending:
                break
            sleep(.03)
        assert pending is not None
        ticket = pending["ticket"]
        raw, digest = relay.claim_envelope(mailbox, ticket)
        packet = json.loads(raw)
        assert (packet["role"], packet["schema_name"], packet["project_id"]) == (
            "development_cv_preview", "DevelopmentPreviewEnvelope", project.name)
        visible = json.loads(packet["messages"][1][1])
        attempt = visible.pop("attempt")
        assert visible == _CATALOG.model_dump(mode="json")
        assert not tuple(project.iterdir())
        pick = {**_FIXTURE, **({"layout": "v99"} if unlisted_option else {})} if action == "propose" else None
        response = json.dumps({"attempt": attempt, "action": action, "proposal": pick},
                              separators=(",", ":")).encode()
        relay.submit(mailbox, ticket, digest, response)
        result = running.result(timeout=10)
    terminal = relay._read_json(mailbox / ticket / "terminal.json")
    assert terminal["request_sha256"] == digest and terminal["response_sha256"] == sha256(response).hexdigest()
    assert relay._read_json(mailbox / "run.json")["calls"] == 1
    if result.status == "selected":
        assert json.loads(result.proposal_json) == pick
        assert len(bytes.fromhex(result.proposal_sha256)) == 32
    assert terminal["provider_verified"] is False
    assert terminal["actual_model"] is terminal["input_tokens"] is terminal["output_tokens"] is None
    assert not tuple(project.iterdir()), "A role proposal is not approval and has not started a learner."
    return project, generation, binding, result


def _issue(project, generation, binding, selected):
    # This is a policy authorization of a deterministic test, never a human acceptance.
    if (type(selected) is not DevelopmentPreviewResult or selected.status != "selected"
            or binding.project != project.name or binding.generation != int(generation, 16)
            or binding.binding_sha256 != _mapping() or binding.build_sha256 != studio_lifecycle.resume_contract()):
        raise PermissionError("qa_join_proposal_not_allowed")
    choice = json.loads(selected.proposal_json)
    if choice != _FIXTURE:
        raise PermissionError("qa_join_not_fixture")
    candidates = tuple(_CANDIDATES[alias] for alias in choice["candidates"])
    features = tuple(_INPUTS[alias] for alias in choice["inputs"])
    plan = cv.DevelopmentCVPlan(project_id=project.name, build_sha256=binding.build_sha256,
        generation=binding.generation, source_sha256=_SOURCE, view_sha256=_VIEW, row_count=len(_ROWS),
        task="regression", target=_COLS[-1], features=features, metric_id=choice["metric"],
        candidate_sha256s=tuple(map(source_sha256, candidates)), folds=_LAYOUTS[choice["layout"]],
        timeout_seconds=choice["timeout_seconds"])
    receipt_id = canonical_sha256({"kind": _POLICY, "app_proposal": selected.proposal_sha256, "plan": plan.digest()})
    permit = SyntheticDevelopmentCVBinding(project, _PRINCIPAL, generation, binding.build_sha256, _PURPOSE,
                                           receipt_id, plan.digest(), _SOURCE, _VIEW)
    authority = _QAPolicy(permit, cv.ApprovedDevelopmentInput(
        plan.digest(), _SOURCE, "development_only", _ROWS, candidates))
    studio_lifecycle.save(project / "meta.json", {
        "id": project.name, "purpose": _PURPOSE, "principal_sha256": _PRINCIPAL,
        "generation": generation, "resume_contract": binding.build_sha256})
    studio_lifecycle.register(project, os.getpid(), generation)
    return SyntheticDevelopmentCVJob(_PRINCIPAL, generation, receipt_id, plan.digest(), plan, authority)


def _run(project, generation, job, **kwargs):
    return studio_worker.run(project, {"generation": generation}, _synthetic_development_cv=job, **kwargs)


def _assert_cv(project, job, proof):
    assert type(proof) is cv.DevelopmentEvidence and proof.proposal_sha256 == job.plan.digest()
    assert job.host.consumed == 1
    assert [(item.candidate_sha256, item.fold_id, item.train_rows, item.validation_rows, item.metric_id)
            for item in proof.observations] == [(digest, fold.fold_id, 3, 3, "mae")
            for digest in job.plan.candidate_sha256s for fold in job.plan.folds]
    # Independent arithmetic for this specified fixture, not re-reading the fit result.
    assert [item.value for item in proof.observations] == pytest.approx([9, 9, 6, 6], abs=1e-12)
    assert {item.name for item in project.iterdir()} == {"meta.json", "worker.json"}


def _replay_double(request, timeout, *, execution_profile):
    assert execution_profile == SCREEN_FAST and timeout == 20
    with BytesIO(request) as stream:
        header = pickle.load(stream)
        ((validation, _),) = pickle.load(stream)
        assert not stream.read(1)
    source, train = header["source"], header["train"]
    assert tuple(train.columns) == _COLS and tuple(validation.columns) == _COLS[:-1]
    assert set(train.x1).isdisjoint(validation.x1)
    if source == _MEAN:
        prediction = [float(train.y.mean())] * len(validation)
    else:
        assert source == _LINEAR
        prediction = (validation.x1 + 2*validation.x2 + (train.y-train.x1-2*train.x2).mean()).tolist()
    body = json.dumps({"predictions": [prediction]}).encode()
    return struct.pack("!Q", len(body)) + body


def test_replay_join_only_spends_exact_qa_policy_once(tmp_path, monkeypatch):
    project, generation, binding, proposal = _proposal(tmp_path)
    job = _issue(project, generation, binding, proposal)
    calls = []

    def transport_double(*args, **kwargs):
        calls.append(True)
        return _replay_double(*args, **kwargs)

    monkeypatch.setattr(kitchen, "run_worker", transport_double)
    with pytest.raises(PermissionError, match="synthetic_cv_host_only"):
        _run(project, generation, job, dot_transport=object())
    with pytest.raises(PermissionError, match="synthetic_cv_context_unavailable"):
        _run(project, generation, replace(job, receipt_id="different"))
    for altered in ({"metric_id": "rmse"}, {"candidate_sha256s": job.plan.candidate_sha256s[::-1]},
                    {"timeout_seconds": 25}, {"folds": job.plan.folds[::-1]}):
        other = job.plan.model_copy(update=altered)
        with pytest.raises(PermissionError, match="synthetic_cv_context_unavailable"):
            _run(project, generation, replace(job, plan=other, accepted_plan_sha256=other.digest()))
    cross_pair = job.plan.model_copy(update={
        "view_sha256": "b6ad8f78a9ee8f74e03ee0d5f42f981e010915e08f929e2165a0d5805a73bef9"})
    with pytest.raises(PermissionError, match="synthetic_cv_context_mismatch"):
        _run(project, generation, replace(job, plan=cross_pair, accepted_plan_sha256=cross_pair.digest()))
    assert not calls and job.host.consumed == 0
    _assert_cv(project, job, _run(project, generation, job))
    with pytest.raises(PermissionError, match="qa_join_permission_unavailable"):
        _run(project, generation, job)
    assert len(calls) == 4


@pytest.mark.parametrize("action,unknown,expected", [("hold", False, "held"), ("propose", True, "rejected")])
def test_no_policy_receipt_for_hold_or_rejected_options(tmp_path, action, unknown, expected):
    project, generation, binding, proposal = _proposal(tmp_path, action=action, unlisted_option=unknown)
    assert proposal.status == expected and proposal.proposal_sha256 is None
    with pytest.raises(PermissionError, match="qa_join_proposal_not_allowed"):
        _issue(project, generation, binding, proposal)
    assert not tuple(project.iterdir())


def genuine_windows_join(tmp_path):
    # Native Job Object guard: do not patch select_backend, run_worker or kitchen.
    from harness.model_lab.runtime import select_backend

    assert os.name == "nt" and select_backend() == "windows_guarded"
    project, generation, binding, proposal = _proposal(tmp_path)
    job = _issue(project, generation, binding, proposal)
    _assert_cv(project, job, _run(project, generation, job))
    with pytest.raises(PermissionError, match="qa_join_permission_unavailable"):
        _run(project, generation, job)
    assert job.host.consumed == 1
