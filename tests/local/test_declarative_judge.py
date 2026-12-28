"""Synthetic-only exact frozen numeric model, reservation, and aggregate judge tests."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from harness._artifact_io import json_bytes
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, LedgerState
from harness.model_lab import declarative_frozen as frozen, declarative_judge as judge, declarative_baseline as baseline, referee
from harness.model_lab._referee_data import parse_recipe, prepare_frame, resolve_classes


def _sha(value):
    return sha256(value).hexdigest()


def _case(tmp, monkeypatch, task="regression", *, bad_confirmation=False, bad_holdout=False, constant_target=False,
          gates=None, estimator="linear_regularized", baseline_rule=None):
    # Every row is invented. Disjoint IDs and content across all phases;
    # development includes Search+Confirmation only, never final. App host
    # authorizes frozen model fit on the actual pre-split Search subset.
    def dataset(start, length):
        v = np.arange(start, start + length)
        x = v % 3 if task != "regression" else v / 10
        target = x * 3 + 2 if task == "regression" else (v % 2 if task == "binary" else v % 3)
        if task == "binary":
            x = target.copy()
        if constant_target:
            target = np.full(length, 2.0)
        return pd.DataFrame({"id": [f"invented-{i}" for i in v], "x": x,
                             "z": (v * 5) % 11, "target": target})
    source = dataset(0, 180)
    hold_frame = dataset(500, 60)
    if bad_holdout:
        hold_frame["target"] = 0.0
    hold = hold_frame.to_csv(index=False).encode()
    default_gate = {"mean_max": .05} if task == "regression" else {"mean_max": .25} if task == "binary" else {"mean_min": .9}
    doc = dict(task=task, target_col="target", feature_cols=["x", "z"], row_id_col="id",
        split_mode="kfold" if task == "regression" else "stratified_kfold", confirmation_fraction=.25,
        n_splits=3, seed=42, holdout_sha256=_sha(hold), final_fit_scope="development_excluding_confirmation",
        gate=default_gate if gates is None else gates)
    if task == "binary":
        doc.update(classes=[1, 0], objective_spec={"metric_id": "brier"})
    elif task == "multiclass":
        doc.update(classes=[2, 0, 1], objective_spec={"metric_id": "accuracy"})
    else:
        doc.update(objective_spec={"metric_id": "mae"})
    recipe = parse_recipe(doc)
    raw = source.to_csv(index=False).encode()
    # The split and immutable source registration belong to the test's host.
    search = prepare_frame(raw, recipe, search_only=True, preserve_source_rows=True)
    confirm = source.loc[~source.id.isin(search.id)].copy()
    if bad_confirmation:
        confirm["target"] += 1000
    confirm_bytes = confirm.to_csv(index=False).encode()
    search_bytes = search.to_csv(index=False).encode()
    assert len(search) + len(confirm) == len(source) and set(search.id).isdisjoint(confirm.id)
    classes = list(resolve_classes(recipe, search).classes)
    params = ({"alpha": 0.0, "tol": 1e-8} if task == "regression" else {"C": 100.0, "tol": 1e-8}) if estimator == "linear_regularized" else {"max_iter": 30, "max_depth": 4, "min_samples_leaf": 3}
    experiment = {"estimator_id": estimator, "objective": "mse" if task == "regression" else "logloss",
                  "feature_cols": ["x", "z"], "params": params}
    binding = frozen.FrozenTrainingBinding(_sha(raw), _sha(search_bytes), canonical_sha256(doc), referee._engine_digest(),
        canonical_sha256(experiment), _sha(b"invented host test model role decision"), canonical_sha256(classes))
    rec = json_bytes(doc)
    artifact = frozen.fit_frozen(json_bytes({"action": "submit_candidate", "experiment": experiment}), search_bytes, rec, binding)
    final = CustodyLedger.initialize(tmp / "final.sqlite")
    conf = CustodyLedger.initialize(tmp / "confirmation.sqlite")
    monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", final.store_id)
    ctx = CustodyContext(final, "synthetic:test-family", "synthetic:edition-1", ("synthetic:alias",), (_sha(b"alternate invented encoding"),))
    manifest = judge.SyntheticJudgeManifest(ctx.family, ctx.edition, ctx.aliases, _sha(confirm_bytes), _sha(hold),
        ctx.holdout_alias_digests, _sha(rec), _sha(artifact), binding, conf.store_id, final.store_id)
    frozen_baseline = None
    if baseline_rule is not None:
        decision = _sha(b"invented exact app role baseline selection")
        frozen_baseline = baseline.freeze_target_baseline(baseline_rule, decision, search_bytes, rec, binding)
        manifest = replace(manifest, baseline_rule_id=baseline_rule, baseline_sha256=_sha(frozen_baseline),
                           baseline_decision_sha256=decision)
    confirm_path = tmp / "confirmation.csv"; confirm_path.write_bytes(confirm_bytes)
    hold_path = tmp / "holdout.csv"; hold_path.write_bytes(hold)
    common = dict(manifest=manifest, approved_manifest_sha256=manifest.digest(), custody=ctx,
                  confirmation_ledger=conf, recipe_bytes=rec, model_bytes=artifact, baseline_bytes=frozen_baseline)
    confirmation = dict(common, confirmation_path=confirm_path, result_path=tmp / "confirmation.json")
    final_args = dict(common, confirmation_receipt_path=tmp / "confirmation.json", holdout_path=hold_path,
                      result_path=tmp / "holdout.json")
    return manifest, conf, final, confirmation, final_args


def _no(*a, **kw):
    pytest.fail("Protected body must not be opened or scored")


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_actual_frozen_model_confirmation_then_one_final_label_free(tmp_path, monkeypatch, task):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, task)
    c_key, f_key = (manifest._frozen(phase, manifest.digest()) for phase in ("confirmation", "holdout"))
    reads, predictions = [], []
    original = judge._read_body
    def guarded(path, limit):
        if path == c["confirmation_path"]:
            assert conf.state(c_key) == LedgerState("reserved")
            assert final.state(f_key) == LedgerState("unattempted")
            reads.append("confirmation")
        if path == f["holdout_path"]:
            assert final.state(f_key) == LedgerState("reserved")
            assert conf.state(c_key).status == "committed"
            reads.append("holdout")
        return original(path, limit)
    predict = judge.predict_frozen
    def label_free(artifact, digest, binding, feature_csv):
        assert artifact == c["model_bytes"] and digest == manifest.model_sha256 and binding == manifest.binding
        assert feature_csv.splitlines()[0] == b"x,z"
        predictions.append(feature_csv)
        return predict(artifact, digest, binding, feature_csv)
    monkeypatch.setattr(judge, "_read_body", guarded)
    monkeypatch.setattr(judge, "predict_frozen", label_free)
    monkeypatch.setattr(frozen, "make_standard_estimator", _no)
    with pytest.raises(ValueError):
        judge.evaluate_synthetic_holdout(**f)
    assert reads == []
    confirmed = judge.evaluate_synthetic_confirmation(**c)
    assert confirmed["confirmation_passed"] and confirmed["synthetic"] and not confirmed["official_evaluation"]
    assert conf.state(c_key) == LedgerState("committed", _sha(c["result_path"].read_bytes()))
    result = judge.evaluate_synthetic_holdout(**f)
    assert result["synthetic"] is True and result["official_evaluation"] is False
    assert result["confirmation_receipt_sha256"] == conf.state(c_key).result_sha256
    assert result["rows"] == 60 and reads == ["confirmation", "holdout"] and len(predictions) == 2
    assert final.state(f_key) == LedgerState("committed", _sha(f["result_path"].read_bytes()))
    # Aggregate only. No raw labels, paths, keys, identity text or private rows.
    assert set(result) == {"schema_version", "phase", "synthetic", "official_evaluation", "manifest_sha256",
        "model_sha256", "custody_binding_sha256", "metric_id", "rows", "score", "confirmation_receipt_sha256"}
    assert not any(str(v) in json.dumps(result) for v in (manifest.family, manifest.edition, manifest.final_store_id, f["holdout_path"]))
    with pytest.raises(ValueError):
        judge.evaluate_synthetic_holdout(**dict(f, result_path=tmp_path / "second.json"))
    assert reads == ["confirmation", "holdout"]


def test_failed_confirmation_cannot_authorize_final(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, bad_confirmation=True)
    result = judge.evaluate_synthetic_confirmation(**c)
    assert result["confirmation_passed"] is False
    assert conf.state(manifest._frozen("confirmation", manifest.digest())).status == "committed"
    with pytest.raises(ValueError, match="passing frozen"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "unattempted"
    assert not f["result_path"].exists()


def test_digest_mismatch_consumes_without_score_and_cannot_retry(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    hold = f["holdout_path"].read_bytes(); f["holdout_path"].write_bytes(hold + b"\n")
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises(ValueError, match="reservation was consumed"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())) == LedgerState("closed_without_result")
    assert not f["result_path"].exists()
    f["holdout_path"].write_bytes(hold)
    with pytest.raises(ValueError, match="already spent"):
        judge.evaluate_synthetic_holdout(**f)


@pytest.mark.parametrize("damage", ["manifest-pin", "host-family", "host-alias", "edition", "store-pin", "recipe", "model", "proof", "missing-proof", "proof-alias"])
def test_mismatch_rejected_without_protected_read(tmp_path, monkeypatch, damage):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    if damage == "manifest-pin": f["approved_manifest_sha256"] = "a" * 64
    elif damage == "host-family": f["custody"] = replace(f["custody"], family="synthetic:other")
    elif damage == "host-alias": f["custody"] = replace(f["custody"], aliases=())
    elif damage == "edition": f["custody"] = replace(f["custody"], edition="synthetic:other-edition")
    elif damage == "store-pin": monkeypatch.setenv("HARNESS_ISOLATED_EVALUATOR_STORE_ID", "0" * 32)
    elif damage == "recipe": f["recipe_bytes"] += b" "
    elif damage == "model": f["model_bytes"] += b" "
    elif damage == "proof": f["confirmation_receipt_path"].write_bytes(b'{}')
    elif damage == "missing-proof": f["confirmation_receipt_path"] = tmp_path / "absent.json"
    else: f["confirmation_receipt_path"] = f["holdout_path"]
    original = judge._read_body
    def guard(path, limit):
        if path == f["holdout_path"]: _no()
        return original(path, limit)
    monkeypatch.setattr(judge, "_read_body", guard)
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises((ValueError, OSError)):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "unattempted"
    assert not f["result_path"].exists()


def test_no_relative_gate_silently_ignored(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, gates={"mean_max": .05, "min_gain": .1})
    monkeypatch.setattr(judge, "_read_body", _no)
    with pytest.raises(ValueError, match="Unsupported"):
        judge.evaluate_synthetic_confirmation(**c)
    assert conf.state(manifest._frozen("confirmation", manifest.digest())).status == "unattempted"


def test_uncertain_publication_remains_reserved_and_never_returns_score(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    def fail(*a, **kw): raise OSError("simulated durable result failure")
    monkeypatch.setattr(judge, "_durable_result", fail)
    with pytest.raises(OSError, match="simulated"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "reserved"
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises(ValueError, match="already spent"):
        judge.evaluate_synthetic_holdout(**f)


def test_distinct_host_manifest_cannot_reopen_spent_family_alias(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    judge.evaluate_synthetic_holdout(**f)
    # A new manifest, new output path and swapped family alias cannot obtain
    # another attempt under these pinned stores. No protected-body metadata
    # supplied by a role can create a new canonical identity.
    renamed = replace(manifest, family=manifest.aliases[0], aliases=(manifest.family,), edition="synthetic:edition-2")
    context = replace(c["custody"], family=renamed.family, aliases=renamed.aliases, edition=renamed.edition)
    retry = dict(c, manifest=renamed, approved_manifest_sha256=renamed.digest(), custody=context,
                 result_path=tmp_path / "new-confirmation.json")
    monkeypatch.setattr(judge, "_read_body", _no)
    with pytest.raises(ValueError, match="conflict"):
        judge.evaluate_synthetic_confirmation(**retry)
    assert not retry["result_path"].exists()


@pytest.mark.parametrize("damage", ["missing-final", "corrupt-final", "replaced-confirmation-store"])
def test_missing_or_damaged_store_does_not_reserve_or_read(tmp_path, monkeypatch, damage):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    if damage == "missing-final":
        final.path.unlink()
    elif damage == "corrupt-final":
        final.path.write_bytes(b"not sqlite")
    else:
        # Same path, wrong externally pinned logical store ID.
        conf.path.rename(tmp_path / "old-confirmation.sqlite")
        CustodyLedger.initialize(conf.path)
    monkeypatch.setattr(judge, "_read_body", _no)
    import sqlite3
    with pytest.raises((OSError, ValueError, sqlite3.DatabaseError)):
        judge.evaluate_synthetic_confirmation(**c)
    assert not c["result_path"].exists()


def test_forged_confirmation_receipt_without_committed_reservation(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    c["result_path"].write_bytes(json_bytes({"confirmation_passed":True, "synthetic": True,
                                               "model_sha256":manifest.model_sha256, "score":0.0}))
    monkeypatch.setattr(judge, "_read_body", _no)
    with pytest.raises(ValueError, match="durable independent"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "unattempted"


def test_no_second_open_if_finish_fails_after_durable_publication(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    def fail(self, *a, **kw):
        assert self.store_id == final.store_id and kw.get("result_sha256")
        assert f["result_path"].exists()
        assert kw["result_sha256"] == _sha(f["result_path"].read_bytes())
        raise OSError("simulated uncertain ledger commit")
    with monkeypatch.context() as m:
        m.setattr(CustodyLedger, "finish", fail)
        with pytest.raises(OSError, match="uncertain"):
            judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())) == LedgerState("reserved")
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises(ValueError, match="already spent"):
        judge.evaluate_synthetic_holdout(**dict(f, result_path=tmp_path / "unspent-looking.json"))


def test_final_digest_must_be_exact_registered_primary_not_an_alias(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch)
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    f["holdout_path"].write_bytes(b"alternate invented encoding")
    assert _sha(f["holdout_path"].read_bytes()) in manifest.holdout_alias_digests
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises(ValueError, match="reservation was consumed"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "closed_without_result"
    assert not f["result_path"].exists()


@pytest.mark.parametrize("task,rule", [("regression","constant_mean"), ("regression","constant_median"),
    ("binary","majority_class"), ("binary","class_prior"), ("multiclass","majority_class"),
    ("multiclass","class_prior")])
def test_exact_selected_baseline_actual_confirmation_and_final_score_same_rows(tmp_path, monkeypatch, task, rule):
    gates = {"mean_max": .05, "min_gain": .1} if task == "regression" else (
        {"mean_max": .25, "min_gain": .1} if task == "binary" else {"mean_min": .9, "min_gain": .1})
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, task, baseline_rule=rule, gates=gates)
    # Both predictors are actual inert model/state replay. Baseline receives
    # only the row count, never candidate features or evaluation targets.
    rule_predict = judge.predict_target_baseline
    calls = []
    def count_only(artifact, digest, binding, rule_id, decision, rows):
        assert artifact == c["baseline_bytes"] and digest == manifest.baseline_sha256 and rule_id == rule
        assert binding == manifest.binding and decision == manifest.baseline_decision_sha256 and type(rows) is int
        calls.append(rows)
        return rule_predict(artifact, digest, binding, rule_id, decision, rows)
    score = judge.score_objective
    seen = []
    def same_population(task, objective, labels, predictions, **kwargs):
        seen.append((objective.metric_id, labels.tolist(), len(predictions)))
        return score(task, objective, labels, predictions, **kwargs)
    monkeypatch.setattr(judge, "predict_target_baseline", count_only)
    monkeypatch.setattr(judge, "score_objective", same_population)
    monkeypatch.setattr(baseline, "fit_baselines", _no)
    confirmed = judge.evaluate_synthetic_confirmation(**c)
    result = judge.evaluate_synthetic_holdout(**f)
    assert confirmed["confirmation_passed"] and confirmed["baseline_gain_passed"]
    assert result["baseline_gain_passed"] and result["strict_baseline_improvement"] and result["comparative_passed"]
    assert result["absolute_gate_passed"] and result["final_gate_passed"] and not result["official_evaluation"]
    assert calls == [confirmed["rows"], result["rows"]] and seen[0] == seen[1] and seen[2] == seen[3]
    assert confirmed["baseline_rule_id"] == result["baseline_rule_id"] == rule
    assert confirmed["baseline_sha256"] == result["baseline_sha256"] == manifest.baseline_sha256
    for receipt in (confirmed, result):
        expected = receipt["baseline_score"] - receipt["score"] if task in {"regression", "binary"} else receipt["score"] - receipt["baseline_score"]
        assert receipt["baseline_gain"] == pytest.approx(expected)


def test_stock_confirmation_tie_passes_only_explicit_zero_with_absolute_gate_final_fails(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, constant_target=True,
        baseline_rule="constant_mean", gates={"mean_max": 0.01, "min_gain": 0.0})
    confirmed = judge.evaluate_synthetic_confirmation(**c)
    assert confirmed["score"] == confirmed["baseline_score"] == confirmed["baseline_gain"] == 0
    assert confirmed["baseline_gain_passed"] and confirmed["confirmation_passed"]
    result = judge.evaluate_synthetic_holdout(**f)
    assert result["score"] == result["baseline_score"] == result["baseline_gain"] == 0
    assert result["baseline_gain_passed"] and not result["strict_baseline_improvement"]
    assert not result["comparative_passed"] and not result["final_gate_passed"]
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "committed"
    with pytest.raises(ValueError, match="already spent"):
        judge.evaluate_synthetic_holdout(**dict(f, result_path=tmp_path / "new-final.json"))


@pytest.mark.parametrize("gates", [{"mean_max": .01}, {"min_gain": 0.0}, {"mean_max": .01, "min_gain": .01}])
def test_confirmation_tie_fails_when_stock_gain_requires_improvement(tmp_path, monkeypatch, gates):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, constant_target=True,
        baseline_rule="constant_mean", gates=gates)
    receipt = judge.evaluate_synthetic_confirmation(**c)
    assert receipt["baseline_gain"] == 0 and not receipt["baseline_gain_passed"] and not receipt["confirmation_passed"]
    with pytest.raises(ValueError, match="passing frozen"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "unattempted"


def test_bad_measured_final_score_and_negative_gain_are_committed_not_retried(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, bad_holdout=True, baseline_rule="constant_mean",
                                      gates={"mean_max": .1, "min_gain": .01})
    assert judge.evaluate_synthetic_confirmation(**c)["confirmation_passed"]
    result = judge.evaluate_synthetic_holdout(**f)
    assert result["score"] > result["baseline_score"] and result["baseline_gain"] < 0
    assert not result["comparative_passed"] and not result["final_gate_passed"]
    assert final.state(manifest._frozen("holdout", manifest.digest())) == LedgerState("committed", _sha(f["result_path"].read_bytes()))
    with pytest.raises(ValueError, match="already spent"):
        judge.evaluate_synthetic_holdout(**dict(f, result_path=tmp_path / "new-final.json"))


@pytest.mark.parametrize("damage", ["missing", "artifact", "rule", "decision", "unregistered"])
def test_exact_baseline_binding_rejected_before_protected_read(tmp_path, monkeypatch, damage):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, baseline_rule="constant_mean")
    if damage == "missing": c["baseline_bytes"] = None
    elif damage == "artifact": c["baseline_bytes"] += b" "
    else:
        if damage == "rule": mutation = dict(baseline_rule_id="constant_median")
        elif damage == "decision": mutation = dict(baseline_decision_sha256="a" * 64)
        else: mutation = dict(baseline_rule_id=None, baseline_sha256=None, baseline_decision_sha256=None)
        changed = replace(manifest, **mutation)
        c.update(manifest=changed, approved_manifest_sha256=changed.digest())
    monkeypatch.setattr(judge, "_read_body", _no)
    with pytest.raises(ValueError):
        judge.evaluate_synthetic_confirmation(**c)
    assert not c["result_path"].exists()


def test_tampered_committed_baseline_gain_proof_cannot_open_final(tmp_path, monkeypatch):
    manifest, conf, final, c, f = _case(tmp_path, monkeypatch, baseline_rule="constant_mean")
    receipt = judge.evaluate_synthetic_confirmation(**c)
    assert receipt["confirmation_passed"]
    receipt["baseline_gain"] += 1.0
    c["result_path"].write_bytes(json_bytes(receipt))
    monkeypatch.setattr(judge, "predict_frozen", _no)
    with pytest.raises(ValueError, match="digest differs"):
        judge.evaluate_synthetic_holdout(**f)
    assert final.state(manifest._frozen("holdout", manifest.digest())).status == "unattempted"
