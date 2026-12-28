"""Synthetic-only, one-use numeric model judge with independent Confirmation.

This is an app-owned evaluator interface, NOT an enabled production route.
The trusted host supplies a separately pinned manifest, canonical source registry,
existing stores and immutable frozen artifact. Never construct that authority
from a research-role response. Store identity pins do not prove durable custody
or distinct source populations; those remain deployment prerequisites.
"""
from dataclasses import asdict, dataclass, replace
import csv
import io
import math
import os
from pathlib import Path
import re
import stat

import pandas as pd

from harness import _llm_json
from harness._artifact_io import json_bytes, sha256, require_plain
from harness.contracts.common import canonical_sha256
from harness.evaluator_reservation import CustodyContext, CustodyLedger, FrozenEvaluation, LedgerState
from ._referee_data import parse_recipe, prepare_frame
from ._referee_metrics import lower_is_better, objective_for, score_objective
from .declarative_baseline import TARGET_ONLY_RULES, read_baseline_manifest, predict_target_baseline
from .declarative_dev import MAX_DATA_BYTES, MAX_ROWS, MAX_FOLDS, _SUPPORTED_METRICS, _numeric
from .declarative_frozen import (
    MAX_RECIPE_BYTES, TRANSFORMED_MODEL_SCHEMA, FrozenTrainingBinding, _read_csv, predict_frozen, read_frozen_manifest,
)

_SCHEMA = "synthetic-declarative-judge.v1"
_RECEIPT_SCHEMA = "synthetic-declarative-judge-receipt.v1"
_MAX_RECEIPT = 16384


def _digest(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a pinned SHA-256 digest.")
    return value


def _store_pin(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Expected an existing pinned evaluation store.")
    return value


@dataclass(frozen=True)
class SyntheticJudgeManifest:
    """Trusted host manifest for an invented-data fixture only (never role input)."""
    family: str
    edition: str
    aliases: tuple[str, ...]
    confirmation_sha256: str
    holdout_sha256: str
    holdout_alias_digests: tuple[str, ...]
    recipe_file_sha256: str
    model_sha256: str
    binding: FrozenTrainingBinding
    confirmation_store_id: str
    final_store_id: str
    baseline_rule_id: str | None = None
    baseline_sha256: str | None = None
    baseline_decision_sha256: str | None = None

    def __post_init__(self):
        if (type(self.aliases) is not tuple or type(self.holdout_alias_digests) is not tuple
                or any(type(s) is not str or not s.startswith("synthetic:") or len(s) <= 10
                       for s in (self.family, self.edition, *self.aliases))
                or type(self.binding) is not FrozenTrainingBinding):
            raise ValueError("This prototype accepts only explicitly synthetic host manifests.")
        self._validate_fields()

    def _validate_fields(self):
        # Reuse the durable store's canonical identity and digest constraints.
        final = self._frozen("holdout", "0" * 64)
        object.__setattr__(self, "aliases", final.aliases)
        object.__setattr__(self, "holdout_alias_digests", final.holdout_alias_digests)
        for value in (self.confirmation_sha256, self.holdout_sha256, self.recipe_file_sha256, self.model_sha256):
            _digest(value)
        _store_pin(self.confirmation_store_id)
        _store_pin(self.final_store_id)
        baseline = (self.baseline_rule_id, self.baseline_sha256, self.baseline_decision_sha256)
        if any(value is not None for value in baseline):
            if type(self.baseline_rule_id) is not str or self.baseline_rule_id not in TARGET_ONLY_RULES:
                raise ValueError("Require an exact supported target-only baseline selection.")
            _digest(self.baseline_sha256)
            _digest(self.baseline_decision_sha256)
        inputs = (self.binding.source_sha256, self.binding.training_sha256, self.confirmation_sha256,
                  self.holdout_sha256, *self.holdout_alias_digests)
        if len(set(inputs)) != len(inputs) or self.confirmation_store_id == self.final_store_id:
            raise ValueError("Require distinct training/Confirmation/Holdout content and stores.")

    def digest(self):
        return sha256(json_bytes({"schema_version": _SCHEMA, "synthetic": True, **asdict(self)}))

    def _frozen(self, phase, manifest_digest):
        confirmation = phase == "confirmation"
        return FrozenEvaluation(self.family, self.edition, self.aliases,
            self.confirmation_sha256 if confirmation else self.holdout_sha256,
            manifest_digest, self.recipe_file_sha256, self.binding.experiment_sha256, self.model_sha256,
            () if confirmation else self.holdout_alias_digests)


def _validate_host(manifest, approved_manifest_sha256, custody, confirmation_ledger,
                   recipe_bytes, model_bytes, baseline_bytes):
    return _validate_frozen_host(manifest, approved_manifest_sha256, custody, confirmation_ledger,
        recipe_bytes, model_bytes, baseline_bytes, manifest_type=SyntheticJudgeManifest)


def _validate_frozen_host(manifest, approved_manifest_sha256, custody, confirmation_ledger,
                          recipe_bytes, model_bytes, baseline_bytes, *, manifest_type):
    if (type(manifest) is not manifest_type or manifest.digest() != _digest(approved_manifest_sha256)
            or type(custody) is not CustodyContext or type(custody.ledger) is not CustodyLedger
            or type(confirmation_ledger) is not CustodyLedger):
        raise ValueError("Exact approved synthetic manifest and pinned host stores required.")
    from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
    require_legacy_unmarked_ledgers(custody.ledger, confirmation_ledger)
    if (os.environ.get("HARNESS_ISOLATED_EVALUATOR_STORE_ID") != manifest.final_store_id
            or custody.ledger.store_id != manifest.final_store_id
            or confirmation_ledger.store_id != manifest.confirmation_store_id
            or custody.family != manifest.family or custody.edition != manifest.edition
            or type(custody.aliases) is not tuple or tuple(sorted(custody.aliases)) != manifest.aliases
            or type(custody.holdout_alias_digests) is not tuple
            or tuple(sorted(custody.holdout_alias_digests)) != manifest.holdout_alias_digests):
        raise ValueError("Host source/edition/alias binding or store pin differs from the manifest.")
    for ledger in (custody.ledger, confirmation_ledger):
        if not stat.S_ISREG(require_plain(ledger.path).st_mode):
            raise ValueError("A plain existing pinned store is required.")
    if custody.ledger.path.samefile(confirmation_ledger.path):
        raise ValueError("Confirmation and Holdout require distinct pinned stores.")
    if (type(recipe_bytes) is not bytes or not 0 < len(recipe_bytes) <= MAX_RECIPE_BYTES
            or sha256(recipe_bytes) != manifest.recipe_file_sha256):
        raise ValueError("Recipe file differs from the admitted manifest.")
    document = _llm_json.loads(recipe_bytes)
    if canonical_sha256(document) != manifest.binding.recipe_sha256:
        raise ValueError("Registered recipe differs from the frozen training binding.")
    recipe = parse_recipe(document)
    info = read_frozen_manifest(model_bytes, manifest.model_sha256, manifest.binding)
    objective = objective_for(recipe)
    minimize = lower_is_better(objective)
    direction = "max" if minimize else "min"
    selected_baseline = manifest.baseline_rule_id is not None
    if selected_baseline:
        baseline_info = read_baseline_manifest(baseline_bytes, manifest.baseline_sha256, manifest.binding,
                                               manifest.baseline_rule_id, manifest.baseline_decision_sha256)
        if any(baseline_info[key] != info[key] for key in ("task", "classes", "training_rows", "binding")):
            raise ValueError("Frozen candidate and selected baseline must share the exact admitted Search training binding.")
    elif baseline_bytes is not None:
        raise ValueError("An unregistered baseline may not be supplied.")
    # No automatic strongest baseline. Relative gain is meaningful only with
    # the explicitly selected, frozen target-only rule; secondary unsupported.
    allowed_gates = {f"mean_{direction}", f"worst_{direction}"} | ({"min_gain"} if selected_baseline else set())
    if (recipe.task not in _SUPPORTED_METRICS or objective.metric_id not in _SUPPORTED_METRICS[recipe.task]
            or objective.params or recipe.task != info["task"] or recipe.chronological
            or recipe.feature_available_on or recipe.history_policy or recipe.slice_specs
            or recipe.confirmation_fraction is None or not 2 <= recipe.n_splits <= MAX_FOLDS
            or recipe.final_fit_scope != "development_excluding_confirmation"
            or (not recipe.gate and not selected_baseline) or set(recipe.gate) - allowed_gates
            or recipe.secondary_gates or recipe.min_promotion_gain is not None
            or recipe.release_error_examples or recipe.release_regression_holdout_rows
            or recipe.holdout_sha256 != manifest.holdout_sha256
            or set(recipe.holdout_digests) - {manifest.holdout_sha256, *manifest.holdout_alias_digests}):
        raise ValueError("Unsupported synthetic static study or incomplete registered Confirmation gate.")
    features = info["feature_cols"]
    classes = tuple(info["classes"])
    forbidden = {recipe.target_col, *recipe.auxiliary_target_cols, recipe.row_id_col, recipe.group_col,
                 recipe.duplicate_unit_col, *recipe.time_columns}
    if (not recipe.feature_cols or not set(features) <= set(recipe.feature_cols)
            or set(features) & forbidden or (recipe.classes and recipe.classes != classes)):
        raise ValueError("Frozen model features or class order differ from the admitted recipe.")
    # Class vocabulary comes exclusively from the frozen Search model, never
    # from the confirmation/holdout labels or re-resolving on those labels.
    recipe = replace(recipe, classes=classes)
    return recipe, info, objective, minimize


def _read_body(path, limit):
    """Open exactly once, after reserve; bounded plain file, no symlink follow."""
    if type(path) is not str and not isinstance(path, Path):
        raise ValueError("Expected a trusted local fixture path.")
    fd = os.open(Path(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(stream.fileno())
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= limit:
            raise ValueError("Invalid fixture file.")
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("Fixture content exceeds its registered bounds.")
    return raw


def _output_path(path):
    path = Path(path).absolute()
    if not stat.S_ISDIR(require_plain(path.parent).st_mode):
        raise ValueError("Expected an existing plain result directory.")
    try:
        path.lstat()
    except FileNotFoundError:
        return path
    raise ValueError("Result path already exists; do not overwrite evaluation evidence.")


def _durable_result(path, payload):
    data = json_bytes(payload)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    # The prototype's durability claim requires a POSIX filesystem with
    # directory fsync support. Leave reservation spent on any failure.
    fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if _read_body(path, _MAX_RECEIPT) != data:
        raise ValueError("Could not verify durable aggregate receipt.")
    return sha256(data)


def _passes(recipe, score, minimize):
    return all(score <= limit if minimize else score >= limit for key, limit in recipe.gate.items()
               if key != "min_gain")


def _gain_and_gate(recipe, objective, candidate, baseline):
    # Match stock absolute directional gain and the registered Confirmation
    # semantics, including its explicitly registered zero-gain tie rule.
    from . import referee
    metric = objective.metric_id
    gain = referee._gain(recipe, {metric: baseline}, {metric: candidate})
    if gain is None or not math.isfinite(gain):
        raise ValueError("Registered comparative gain is undefined.")
    return float(gain), referee._passes_gain(recipe, {"baseline_gain": gain})


def _base_receipt(manifest, phase, frozen, ledger, objective):
    context = CustodyContext(ledger, frozen.family, frozen.edition, frozen.aliases, frozen.holdout_alias_digests)
    result = {"schema_version": _RECEIPT_SCHEMA, "phase": phase, "synthetic": True,
            "official_evaluation": False, "manifest_sha256": manifest.digest(),
            "model_sha256": manifest.model_sha256, "custody_binding_sha256": context.binding_sha256(frozen),
            "metric_id": objective.metric_id}
    if manifest.baseline_rule_id is not None:
        result.update(baseline_rule_id=manifest.baseline_rule_id, baseline_sha256=manifest.baseline_sha256,
                      baseline_decision_sha256=manifest.baseline_decision_sha256)
    return result


def _valid_confirmation(path, manifest, recipe, objective, minimize, confirmation_ledger):
    return _valid_confirmation_record(path, manifest, recipe, objective, minimize,
        confirmation_ledger, base_receipt=_base_receipt)


def _valid_confirmation_record(path, manifest, recipe, objective, minimize, confirmation_ledger, *, base_receipt):
    frozen = manifest._frozen("confirmation", manifest.digest())
    state = confirmation_ledger.state(frozen)
    if state.status != "committed" or not state.result_sha256:
        raise ValueError("Require durable independent synthetic Confirmation for this exact frozen model.")
    raw = _read_body(path, _MAX_RECEIPT)
    if sha256(raw) != state.result_sha256:
        raise ValueError("Confirmation receipt digest differs from its committed custody record.")
    data = _llm_json.loads(raw)
    fixed = base_receipt(manifest, "confirmation", frozen, confirmation_ledger, objective)
    extra = {"rows", "score", "confirmation_passed"}
    if manifest.baseline_rule_id is not None:
        extra.update({"baseline_score", "baseline_gain", "baseline_gain_passed"})
    if (type(data) is not dict or set(data) != set(fixed) | extra
            or any(data[key] != value or type(data[key]) is not type(value) for key, value in fixed.items())
            or type(data["rows"]) is not int or not 1 <= data["rows"] <= MAX_ROWS
            or type(data["score"]) not in (int, float) or not math.isfinite(data["score"])
            or data["confirmation_passed"] is not True or not _passes(recipe, data["score"], minimize)):
        raise ValueError("Synthetic Confirmation receipt is not an exact passing frozen result.")
    if manifest.baseline_rule_id is not None:
        if any(type(data[key]) not in (int, float) or not math.isfinite(data[key])
               for key in ("baseline_score", "baseline_gain")):
            raise ValueError("Invalid comparative Confirmation receipt.")
        gain, passed = _gain_and_gate(recipe, objective, data["score"], data["baseline_score"])
        if data["baseline_gain"] != gain or data["baseline_gain_passed"] is not True or not passed:
            raise ValueError("Synthetic Confirmation did not pass the registered baseline gain gate.")
    return state.result_sha256


def _score(path, expected_sha256, recipe, info, objective, model_bytes, manifest, baseline_bytes):
    return _score_bytes(_read_body(path, MAX_DATA_BYTES), expected_sha256, recipe, info, objective,
                        model_bytes, manifest, baseline_bytes)


def _lexical_feature_csv(header, records, feature_cols):
    """Project validated raw CSV records in frozen feature order, never via pandas.

    The caller already verified the artifact and excluded outcomes, identifiers
    and grouping columns. Preserve lexical values (including empty, "001" and
    "NA") for the very same frozen transformer used on target-free predictions.
    No category vocabulary or other transform parameter is learned here.
    """
    indices = tuple(header.index(name) for name in feature_cols)
    raw = io.BytesIO()
    with io.TextIOWrapper(raw, encoding="utf-8", newline="", write_through=True) as out:
        # CRLF makes the CSV writer quote a bare CR as well as a bare LF.
        writer = csv.writer(out, lineterminator="\r\n")
        writer.writerow(feature_cols)
        for row in records:
            writer.writerow(tuple(row[index] for index in indices))
            if raw.tell() > MAX_DATA_BYTES:
                raise ValueError("Frozen feature projection exceeds its byte limit.")
        return raw.getvalue()


def _score_bytes(raw, expected_sha256, recipe, info, objective, model_bytes, manifest, baseline_bytes):
    if sha256(raw) != expected_sha256:
        raise ValueError("Protected fixture content differs from the registered digest.")
    header, records = _read_csv(raw)
    frame = prepare_frame(raw, recipe, holdout=True)
    if len(frame) != len(records):
        raise ValueError("Prepared evaluation rows differ from the registered fixture.")
    # A separate predictor API receives exactly the frozen input columns and
    # never the original file, target, auxiliary outcomes or index/row IDs.
    if info["schema_version"] == TRANSFORMED_MODEL_SCHEMA:
        feature_csv = _lexical_feature_csv(header, records, info["feature_cols"])
    else:
        values = _numeric(frame, info["feature_cols"])
        feature_csv = pd.DataFrame(values, columns=info["feature_cols"]).to_csv(index=False).encode("utf-8")
    predictions = predict_frozen(model_bytes, manifest.model_sha256, manifest.binding, feature_csv)
    score = score_objective(recipe.task, objective, frame[recipe.target_col], predictions, classes=recipe.classes)
    if score is None or not math.isfinite(float(score)):
        raise ValueError("Registered evaluation metric is undefined.")
    baseline_score = None
    if manifest.baseline_rule_id is not None:
        # Unlike even the candidate predictor, this target-only rule receives
        # no feature CSV: only the same population row count and frozen state.
        rule = predict_target_baseline(baseline_bytes, manifest.baseline_sha256, manifest.binding,
            manifest.baseline_rule_id, manifest.baseline_decision_sha256, len(frame))
        baseline_score = score_objective(recipe.task, objective, frame[recipe.target_col], rule, classes=recipe.classes)
        if baseline_score is None or not math.isfinite(float(baseline_score)):
            raise ValueError("Registered baseline metric is undefined.")
        baseline_score = float(baseline_score)
    return len(frame), float(score), baseline_score


def _evaluate(*, manifest, phase, ledger, recipe, info, objective, minimize, model_bytes,
              fixture, result_path, baseline_bytes=None, proof=None):
    from harness.legacy_recovery_deny import require_legacy_unmarked_ledgers
    require_legacy_unmarked_ledgers(ledger)
    result_path = _output_path(result_path)
    if os.name != "posix":
        raise ValueError("Synthetic durable result publication is POSIX-only in this prototype.")
    frozen = manifest._frozen(phase, manifest.digest())
    attempt = ledger.reserve(frozen)  # first protected body access is strictly below this line
    try:
        rows, score, baseline_score = _score(fixture, frozen.holdout_sha256, recipe, info, objective, model_bytes, manifest, baseline_bytes)
        if baseline_score is not None:
            gain, gain_passed = _gain_and_gate(recipe, objective, score, baseline_score)
    except Exception:
        ledger.finish(frozen, attempt)  # permanent consumed attempt without a score
        raise ValueError("Synthetic evaluation could not be scored; the reservation was consumed.") from None
    payload = {**_base_receipt(manifest, phase, frozen, ledger, objective), "rows": rows, "score": score}
    quality_passed = _passes(recipe, score, minimize)
    if baseline_score is not None:
        payload.update(baseline_score=baseline_score, baseline_gain=gain, baseline_gain_passed=gain_passed)
    if phase == "confirmation":
        payload["confirmation_passed"] = quality_passed and (baseline_score is None or gain_passed)
    else:
        payload["confirmation_receipt_sha256"] = proof
        if baseline_score is not None:
            # A real measured low or tied final score remains a durable
            # result; the independent final strict-improvement gate may fail.
            payload.update(strict_baseline_improvement=gain > 0,
                           comparative_passed=gain_passed and gain > 0,
                           absolute_gate_passed=quality_passed,
                           final_gate_passed=quality_passed and gain_passed and gain > 0)
    # If publication or finish is uncertain, no result is returned. Never
    # reopen data or remove a spent reservation even if a partial file remains.
    digest = _durable_result(result_path, payload)
    if ledger.finish(frozen, attempt, result_sha256=digest) != LedgerState("committed", digest):
        raise ValueError("Synthetic score commit could not be verified.")
    return payload


def evaluate_synthetic_confirmation(*, manifest, approved_manifest_sha256, custody, confirmation_ledger,
                                    recipe_bytes, model_bytes, confirmation_path, result_path, baseline_bytes=None):
    """Evaluate one invented Confirmation fixture with the exact frozen model."""
    recipe, info, objective, minimize = _validate_host(manifest, approved_manifest_sha256, custody,
        confirmation_ledger, recipe_bytes, model_bytes, baseline_bytes)
    # Do not create a confirmation result if final custody already has a record
    # or cannot authenticate its pin and identity.
    if custody.ledger.state(manifest._frozen("holdout", manifest.digest())).status != "unattempted":
        raise ValueError("Final fixture custody is not unused.")
    return _evaluate(manifest=manifest, phase="confirmation", ledger=confirmation_ledger, recipe=recipe,
        info=info, objective=objective, minimize=minimize, model_bytes=model_bytes,
        fixture=confirmation_path, result_path=result_path, baseline_bytes=baseline_bytes)


def evaluate_synthetic_holdout(*, manifest, approved_manifest_sha256, custody, confirmation_ledger,
                               recipe_bytes, model_bytes, confirmation_receipt_path, holdout_path, result_path, baseline_bytes=None):
    """Synthetic-only final judge: consume once, verify digest, aggregate only."""
    recipe, info, objective, minimize = _validate_host(manifest, approved_manifest_sha256, custody,
        confirmation_ledger, recipe_bytes, model_bytes, baseline_bytes)
    # Never inspect a purported receipt that aliases the protected input.
    # Host-owned paths must be kept immutable during each evaluation.
    try:
        same_path = Path(confirmation_receipt_path).samefile(holdout_path)
    except FileNotFoundError:
        same_path = False
    if same_path:
        raise ValueError("Confirmation receipt path aliases the protected fixture.")
    proof = _valid_confirmation(confirmation_receipt_path, manifest, recipe, objective, minimize, confirmation_ledger)
    return _evaluate(manifest=manifest, phase="holdout", ledger=custody.ledger, recipe=recipe,
        info=info, objective=objective, minimize=minimize, model_bytes=model_bytes,
        fixture=holdout_path, result_path=result_path, baseline_bytes=baseline_bytes, proof=proof)
