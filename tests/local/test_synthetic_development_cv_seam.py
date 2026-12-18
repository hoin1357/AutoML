"""Unwired development-only contract proof on one generated source, not a Studio entrypoint.

The only accepted inputs are a tiny fixture cohort and closed example programs. No
way to accept arbitrary files/frames, issue real grants, persist, reserve, promote
or publish. The optional integration test must use the normal guarded worker.
"""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import os
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import pandas as pd

from harness.contracts.common import canonical_sha256
from harness.contracts.modeling import ObjectiveSpec
from harness.model_lab import kitchen
from harness.model_lab._referee_metrics import score_objective
from harness.model_lab.runtime.common import SCREEN_FAST


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


_MEAN = """import numpy as np

def fit(train_df, target_col, context):
    return float(train_df[target_col].mean())

def predict(eval_df, model_state, context):
    return np.full(len(eval_df), model_state)
"""
_OFFSET = """import numpy as np

def fit(train_df, target_col, context):
    return float((train_df[target_col] - train_df['x']).mean())

def predict(eval_df, model_state, context):
    return eval_df['x'].to_numpy() + model_state
"""
_PROGRAMS = {_digest(source): source for source in (_MEAN, _OFFSET)}
_VIEW = "010d87291664f93e461b7013ea7e49408b6dd2cf1ec7d7da9f976977d7ffe128"
_BUILD = "fixture-build-standin-not-production"
_ORDINALS = tuple(range(12))


@dataclass(frozen=True)
class _Proposal:
    source_sha256: str
    project: str
    build: str
    generation: int
    task: str
    target: str
    features: tuple
    metric: str
    # Each tuple explicitly identifies evaluation ordinals in the one development view.
    # The approved protocol trains solely on their complement; no Confirmation or final partition.
    fold_mode: str
    folds: tuple
    candidate_programs: tuple


def _example():
    return _Proposal(_VIEW, "synthetic-project", _BUILD, 1, "regression", "y", ("x",), "mae",
                     "development_complement_only", (_ORDINALS[:6], _ORDINALS[6:]),
                     (_digest(_MEAN), _digest(_OFFSET)))


class _FixtureGrant:
    """An inert, in-memory stand-in. Not evidence of actual owner consent or later custody."""
    def __init__(self, proposal):
        self.exact = canonical_sha256(asdict(proposal))
        self.spent = False

    def consume(self, proposal):
        if self.spent or self.exact != canonical_sha256(asdict(proposal)):
            raise PermissionError("missing_or_stale_exact_development_decision")
        self.spent = True


def _generated_view():
    names = ["x", "y", "unused"]
    rows = [[i, 3+i+(-1 if i%2==0 else 1), 200+i] for i in _ORDINALS]
    if canonical_sha256([names, rows]) != _VIEW:
        raise ValueError("synthetic_view_changed")
    return pd.DataFrame(rows, columns=names)


def _run(proposal, *, grant=None, enable_synthetic=False):
    if enable_synthetic is not True or type(grant) is not _FixtureGrant:
        raise PermissionError("fixture_disabled_or_unapproved")
    if not (type(proposal) is _Proposal and proposal.source_sha256 == _VIEW
            and proposal.project == "synthetic-project" and proposal.build == _BUILD
            and type(proposal.generation) is int and proposal.generation == 1
            and (proposal.task, proposal.target, proposal.features) == ("regression", "y", ("x",))
            and proposal.metric in {"mae", "rmse"}
            and proposal.fold_mode == "development_complement_only"):
        raise ValueError("unsupported_development_plan")
    folds = proposal.folds
    if (type(folds) is not tuple or not 2 <= len(folds) <= 4
            or any(type(ix) is not tuple or len(ix) < 2 for ix in folds)
            or any(type(v) is not int for ix in folds for v in ix)
            or sorted(v for ix in folds for v in ix) != list(_ORDINALS)):
        raise ValueError("invalid_development_folds")
    candidates = proposal.candidate_programs
    if (type(candidates) is not tuple or not candidates or len(set(candidates)) != len(candidates)
            or any(d not in _PROGRAMS for d in candidates)):
        raise ValueError("unknown_candidate")
    grant.consume(proposal)
    frame = _generated_view()
    objective = ObjectiveSpec(metric_id=proposal.metric)
    values = []
    for digest in candidates:
        for fold_index, ev in enumerate(folds):
            tr = [i for i in _ORDINALS if i not in ev]
            inputs = list(proposal.features)
            result = kitchen.run_candidate(
                _PROGRAMS[digest], frame.iloc[tr][[*inputs, proposal.target]],
                frame.iloc[list(ev)][inputs], proposal.target, {"task": proposal.task},
                execution_profile=SCREEN_FAST)
            if (result.execution_profile != SCREEN_FAST or result.model_bytes != b""
                    or result.parity_max_error is not None):
                raise ValueError("unexpected_model_or_profile")
            score = float(score_objective(proposal.task, objective,
                                         frame.iloc[list(ev)][proposal.target], result.predictions))
            if not np.isfinite(score):
                raise ValueError("no_measured_metric")
            values.append((digest, fold_index, len(tr), len(ev), proposal.metric, score))
    # Ordered observations only; no ranking, aggregate default, selection, fit artifact or report.
    return tuple(values)


class TestInternalSyntheticCV(TestCase):
    def test_missing_or_stale_receipt_never_reads_or_enters_worker(self):
        p = _example()
        with patch.object(kitchen, "run_candidate") as fit, patch(__name__+"._generated_view") as read:
            for grant, enable in ((None, True), (_FixtureGrant(p), False)):
                with self.assertRaises(PermissionError):
                    _run(p, grant=grant, enable_synthetic=enable)
            for change in ({"metric":"rmse"}, {"candidate_programs":p.candidate_programs[::-1]},
                           {"folds":p.folds[::-1]}):
                with self.assertRaises(PermissionError):
                    _run(replace(p, **change), grant=_FixtureGrant(p), enable_synthetic=True)
            for change in ({"source_sha256":"0"*64}, {"task":"binary"}, {"build":"other"},
                           {"generation":True}, {"folds":((0, 1), (1, 2))},
                           {"candidate_programs":()}, {"features":("x","unused")}):
                q = replace(p, **change)
                with self.assertRaises(ValueError):
                    _run(q, grant=_FixtureGrant(q), enable_synthetic=True)
            read.assert_not_called()
            fit.assert_not_called()

    def test_projected_frames_and_registered_metric_with_stub_transport(self):
        p = _example()
        calls = []

        def response(request, timeout):
            self.assertEqual(request["mode"], "fit")
            self.assertEqual(request["execution_profile"], SCREEN_FAST)
            tr, target = request["train"], request["target_col"]
            ev, _ = request["batches"][0]
            self.assertEqual(list(tr), ["x", "y"])
            self.assertEqual(target, "y")
            self.assertEqual(list(ev), ["x"])
            self.assertTrue(set(tr.x).isdisjoint(ev.x))
            calls.append((_digest(request["source"]), list(ev.x)))
            return ([np.zeros(len(ev))], b"", None) # No real worker/fit in this test.
        g = _FixtureGrant(p)
        with patch.object(kitchen, "_request", side_effect=response):
            out = _run(p, grant=g, enable_synthetic=True)
            with self.assertRaises(PermissionError):
                _run(p, grant=g, enable_synthetic=True)
        self.assertEqual(len(calls), 4)
        self.assertEqual([(row[0],row[1]) for row in out],
                         [(c,f) for c in p.candidate_programs for f in (0,1)])
        np.testing.assert_allclose([r[-1] for r in out], [5.5,11.5]*2, rtol=0, atol=1.e-12)
        self.assertEqual([fold for _,fold in calls], [list(p.folds[0]),list(p.folds[1])]*2)

    def test_worker_failure_never_produces_a_substitute_or_partial_score_list(self):
        p = _example()
        with patch.object(kitchen, "run_candidate", side_effect=RuntimeError("unavailable")) as fit:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                _run(p, grant=_FixtureGrant(p), enable_synthetic=True)
            self.assertEqual(fit.call_count, 1)

    @skipUnless(os.environ.get("AUTOML_QA_SYNTHETIC_GUARDED_CV") == "1", "explicit guarded contract run only")
    def test_actual_guarded_worker_scores_two_authored_programs_on_internal_folds(self):
        assert_actual_guarded_development_cv()


def assert_actual_guarded_development_cv():
    # No monkeypatch, file input, network role, fit override or fallback.
    p = _example()
    out = _run(p, grant=_FixtureGrant(p), enable_synthetic=True)
    assert [(r[0], r[1], r[2], r[3], r[4]) for r in out] == [
        (c, f, 6, 6, "mae") for c in p.candidate_programs for f in (0,1)]
    np.testing.assert_allclose([r[-1] for r in out], [6.,6.,1.,1.], rtol=0, atol=1.e-12)
