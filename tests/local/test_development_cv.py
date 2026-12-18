"""Exact approval and registered development metrics; no claim of physical fit."""
from dataclasses import replace
from math import sqrt
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from harness.contracts.common import canonical_sha256
from harness.model_lab import development_cv as cv, kitchen
from harness.model_lab.candidates.bundle import source_sha256
from harness.model_lab.runtime.common import SCREEN_FAST


_MEAN = """def fit(train_df, target_col, context):
    return float(train_df[target_col].mean())

def predict(eval_df, model_state, context):
    return [model_state] * len(eval_df)
"""
_OFFSET = """def fit(train_df, target_col, context):
    return float((train_df[target_col] - train_df['x']).mean())

def predict(eval_df, model_state, context):
    return eval_df['x'].to_numpy() + model_state
"""
_ROWS = tuple((i, 2*i+1) for i in range(6))


def example(metric_id="mae"):
    return cv.DevelopmentCVPlan(
        project_id="dev-example", build_sha256="b"*64, generation=2, source_sha256="a"*64,
        view_sha256=cv.development_view_sha256(("x", "y"), _ROWS), row_count=6,
        task="regression", target="y", features=("x",), metric_id=metric_id,
        candidate_sha256s=(source_sha256(_OFFSET), source_sha256(_MEAN)), timeout_seconds=9,
        folds=(cv.DevelopmentFold(fold_id="first", train=(5, 3, 4), validation=(2, 0, 1)),
               cv.DevelopmentFold(fold_id="second", train=(1, 2, 0), validation=(4, 5, 3))),
    )


class FixtureAuthority:
    """Inert in-process stand-in; does not imply that Studio has a receipt service."""

    def __init__(self, plan, **wrong):
        self.accepted = plan.digest()
        self.input = replace(cv.ApprovedDevelopmentInput(
            self.accepted, plan.source_sha256, "development_only", _ROWS, (_OFFSET, _MEAN)), **wrong)
        self.used = False
        self.calls = 0

    def consume(self, receipt_id, *, proposal_sha256):
        self.calls += 1
        if receipt_id != "accepted" or self.used or self.accepted != proposal_sha256:
            raise PermissionError("fixture_receipt_denied")
        self.used = True
        return self.input


class TestDevelopmentCV(TestCase):
    def test_disabled_or_invalid_plan_never_opens_source(self):
        plan = example()
        authority = FixtureAuthority(plan)
        with self.assertRaises(PermissionError):
            cv.execute_development_cv(plan, receipt_id="accepted", authority=authority)
        with self.assertRaises(PermissionError):
            cv.execute_development_cv(plan, receipt_id="accepted", authority=authority, enabled=1)
        for mut in ({"metric_id": None}, {"task": "binary"}, {"timeout_seconds": None},
                    {"features": ("x", "y")}, {"folds": (plan.folds[0], plan.folds[0])},
                    {"folds": (plan.folds[0], plan.folds[1].model_copy(update={"train": (4, 0)}))}):
            with self.subTest(mut=mut), self.assertRaises(ValidationError):
                cv.execute_development_cv(plan.model_copy(update=mut), receipt_id="accepted",
                                          authority=authority, enabled=True)
        self.assertEqual(authority.calls, 0)

    def test_exact_approval_cannot_change_scope_fold_candidate_or_metric(self):
        plan = example()
        with patch.object(kitchen, "run_candidate") as fit:
            for mut in ({"generation": 3}, {"source_sha256": "c"*64}, {"metric_id": "rmse"},
                        {"candidate_sha256s": plan.candidate_sha256s[::-1]}, {"folds": plan.folds[::-1]},
                        {"folds": (plan.folds[0].model_copy(update={"train": (3, 5, 4)}), plan.folds[1])}):
                with self.subTest(mut=mut), self.assertRaises(PermissionError):
                    cv.execute_development_cv(plan.model_copy(update=mut), receipt_id="accepted",
                                              authority=FixtureAuthority(plan), enabled=True)
            fit.assert_not_called()

    def test_bad_authoritative_input_never_starts_candidates(self):
        plan = example()
        with patch.object(kitchen, "run_candidate") as fit:
            for mut in ({"source_sha256": "0"*64}, {"proposal_sha256": "0"*64},
                        {"view_purpose": "other"}, {"rows": _ROWS[::-1]}, {"rows": _ROWS[:-1]},
                        {"rows": ((float("nan"), 1), *_ROWS[1:])},
                        {"candidate_sources": (_OFFSET, _MEAN+"# changed\n")}):
                with self.subTest(mut=mut), self.assertRaises((PermissionError, ValueError)):
                    cv.execute_development_cv(plan, receipt_id="accepted",
                                              authority=FixtureAuthority(plan, **mut), enabled=True)
            fit.assert_not_called()

    def test_explicit_development_metrics_on_exact_fold_projections_with_stub_transport(self):
        for metric_id, expected_pair in (("mae", (3, 6)), ("rmse", (sqrt(29/3), sqrt(116/3)))):
            plan = example(metric_id)
            authority = FixtureAuthority(plan)
            calls = []

            def respond(request, timeout):
                train = request["train"]
                validation, context = request["batches"][0]
                source = request["source"]
                self.assertEqual(request["execution_profile"], SCREEN_FAST)
                self.assertEqual(request["mode"], "fit")
                self.assertEqual(timeout, 9)
                self.assertEqual(context, {"task": "regression"})
                self.assertEqual(tuple(train.columns), ("x", "y"))
                self.assertEqual(tuple(validation.columns), ("x",))
                self.assertTrue(set(train.x).isdisjoint(validation.x))
                calls.append((source_sha256(source), tuple(train.x), tuple(validation.x)))
                predicted = (validation.x.to_numpy() + float((train.y - train.x).mean())
                             if source == _OFFSET else np.full(len(validation), float(train.y.mean())))
                return ([predicted], b"", None)

            with patch.object(kitchen, "_request", side_effect=respond):
                evidence = cv.execute_development_cv(plan, receipt_id="accepted", authority=authority, enabled=True)
                with self.assertRaises(PermissionError):
                    cv.execute_development_cv(plan, receipt_id="accepted", authority=authority, enabled=True)
            self.assertEqual(evidence.proposal_sha256, plan.digest())
            self.assertEqual(calls, [(candidate, fold.train, fold.validation)
                                     for candidate in plan.candidate_sha256s for fold in plan.folds])
            self.assertEqual([(r.candidate_sha256, r.fold_id, r.train_rows, r.validation_rows, r.metric_id)
                              for r in evidence.observations],
                             [(c, f.fold_id, 3, 3, metric_id) for c in plan.candidate_sha256s for f in plan.folds])
            self.assertNotEqual(evidence.digest(), canonical_sha256({}))
            np.testing.assert_allclose([r.value for r in evidence.observations],
                                       [n for n in expected_pair for _ in range(2)], atol=1.e-12, rtol=0)

    def test_no_substitute_or_partial_evidence_after_worker_failure(self):
        plan = example()
        authority = FixtureAuthority(plan)
        ok = kitchen.KitchenResult(np.zeros(3), b"", None, SCREEN_FAST)
        with patch.object(kitchen, "run_candidate", side_effect=[ok, RuntimeError("unavailable")]) as fit:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                cv.execute_development_cv(plan, receipt_id="accepted", authority=authority, enabled=True)
            self.assertEqual(fit.call_count, 2)
            with self.assertRaises(PermissionError):
                cv.execute_development_cv(plan, receipt_id="accepted", authority=authority, enabled=True)
            self.assertEqual(fit.call_count, 2)
