"""Host-owned, publication-only Studio seam; independent of worker state.

The server injects a trusted loader for existing evaluator-owned artifacts.
A client, worker status file, role response or project path never supplies
receipt authority. Each access rechecks the consumed registry identity and
its exact committed aggregate/frozen model. There is no source access,
evaluation, refit, recovery launch or stock deployment artifact here.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from time import time
from uuid import uuid4

from ._artifact_io import ArtifactIntegrityError, json_bytes, read_artifact_bytes, require_plain, sha256
from .assessment_host import AssessmentHostRegistry
from .combined_assessment_authority import CombinedAssessmentHostAuthority
from .model_lab.declarative_dev import MAX_DATA_BYTES, MAX_ROWS
from .reporting.declarative_assessment_report import (
    FixtureReportInputs, FixturePredictionResult, read_fixture_assessment, render_fixture_assessment_html,
    render_fixture_assessment_markdown, fixture_prediction_template, predict_committed_fixture,
    AppAssessmentReportInputs, AppAssessmentEvidence, AppAssessmentPredictionResult,
    CombinedAppAssessmentEvidence, CombinedAppAssessmentPredictionResult, read_app_assessment,
    render_app_assessment_html, render_app_assessment_markdown, app_prediction_template,
    predict_committed_app,
)

_ID = re.compile(r"[0-9a-f]{32}")
_PREDICTION_BYTES = 32 * 1024 * 1024
_UNAVAILABLE = (OSError, ValueError, ArtifactIntegrityError, sqlite3.Error, KeyError, TypeError, AttributeError, OverflowError)


def _id(value):
    if type(value) is not str or not _ID.fullmatch(value):
        raise ValueError("Invalid exact assessment project or result identity.")
    return value


def _directory(path):
    info = require_plain(path)
    if not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("Expected a plain private existing assessment storage directory.")
    return path


class AssessmentPublication:
    """Server-owned validated publication; fixture and native evaluator schemas separate.

    `read_committed(project_id)` is a host-only resolver of the fixed evaluator
    state directory (Path), or legacy sealed FixtureReportInputs. It must not
    continue an unfinished study or open a protected body. Native evaluation
    always goes through the existing evaluator-owned publication loader, then
    the reporting adapter independently verifies the receipt/gate binding.
    `prediction_root` must be a private directory outside research storage.
    """

    def __init__(self, registry, read_committed, prediction_root):
        if type(registry) is not AssessmentHostRegistry or not callable(read_committed):
            raise ValueError("Require the trusted assessment registry and receipt-only loader.")
        self.registry = registry
        self._load = read_committed
        self.root = _directory(Path(prediction_root).absolute())

    def read(self, project_id):
        try:
            return self._verified_read(project_id)
        except _UNAVAILABLE:
            # Never surface a private evaluator path, claim, SQL error or
            # corrupt artifact contents to the browser.
            raise ValueError("No verified committed assessment publication.") from None

    def _verified_read(self, project_id):
        claim = self.registry.claimed_for_publication(_id(project_id))
        authority = claim.authority
        inputs = self._load(project_id)
        if isinstance(inputs, Path):
            inputs = AppAssessmentReportInputs(inputs, self.registry, project_id)
            return inputs, read_app_assessment(inputs)
        if (type(inputs) is not FixtureReportInputs or not authority.final_capable
                or type(authority) is CombinedAssessmentHostAuthority):
            raise ValueError("No supported committed evaluator result for this project.")
        manifest, binding = inputs.manifest, inputs.sealed_binding
        source = authority.receipt.source
        # A report from another consumed project (even one with a valid
        # committed score) must not be accepted under this project.
        if (binding is None or manifest.binding.source_sha256 != authority.development_sha256
                or (manifest.family, manifest.edition, manifest.aliases) != (source.family, source.edition, source.aliases)
                or manifest.holdout_sha256 != authority.receipt.normalized_sha256
                or manifest.holdout_alias_digests != authority.holdout_alias_digests
                or (manifest.confirmation_store_id, manifest.final_store_id) != (
                    authority.confirmation_store_id, authority.final_store_id)
                or inputs.confirmation_ledger.path != self.registry._confirmation.path
                or inputs.custody.ledger.path != self.registry._final.path
                or binding.authority_sha256 != authority.authority_sha256
                or binding.intake_receipt_sha256 != authority.receipt.receipt_sha256
                or binding.intake_store_id != authority.intake_store_id
                or (binding.requested_model, binding.requested_effort) != (authority.model, authority.effort)):
            raise ValueError("Committed receipt does not belong to the exact consumed project authority.")
        return inputs, read_fixture_assessment(inputs)

    def _predictions_dir(self, project_id, *, create=False):
        _directory(self.root)
        path = self.root / _id(project_id)
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        return _directory(path)

    def _result(self, path, evidence):
        info = require_plain(path)
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
            raise ValueError("Require a private prediction result.")
        raw = read_artifact_bytes(path, limit=_PREDICTION_BYTES)
        doc = json.loads(raw)
        if (type(doc) is not dict or set(doc) != {"id", "created", "prediction", "input_sha256"}
                or doc["id"] != _id(path.stem)
                or type(doc["created"]) not in (int, float) or not math.isfinite(doc["created"])
                or type(doc["prediction"]) is not dict
                or type(doc["input_sha256"]) is not str or not re.fullmatch("[0-9a-f]{64}", doc["input_sha256"])):
            raise ValueError("Invalid stored assessment prediction identity.")
        schema = doc["prediction"].get("schema_version")
        combined = type(evidence) is CombinedAppAssessmentEvidence
        if combined:
            if schema != "app-owned-combined-frozen-prediction.v2":
                raise ValueError("Combined assessment requires its own prediction receipt schema.")
            value = CombinedAppAssessmentPredictionResult.model_validate(doc["prediction"])
            if value.derivation_sha256 != evidence.derivation_sha256:
                raise ValueError("Stored prediction differs from the combined-source derivation.")
        else:
            if schema == "app-owned-combined-frozen-prediction.v2":
                raise ValueError("Combined prediction cannot publish under a separate-source assessment.")
            value = (AppAssessmentPredictionResult if schema == "app-owned-frozen-prediction.v1"
                     else FixturePredictionResult).model_validate(doc["prediction"])
        if (value.final_receipt_sha256 != evidence.final_receipt_sha256
                or value.model_sha256 != evidence.model_sha256 or not evidence.prediction_available
                or value.fixture_only != evidence.fixture_only or value.synthetic != evidence.synthetic
                or value.official_evaluation != evidence.official_evaluation
                or not 1 <= len(value.predictions) <= MAX_ROWS):
            raise ValueError("Stored prediction differs from the same committed result/model.")
        kind = value.prediction_kind
        if kind == "numeric_value":
            if value.class_order or any(type(row) is not float or not math.isfinite(row) for row in value.predictions):
                raise ValueError("Stored numeric prediction shape differs.")
        elif kind == "positive_class_probability":
            if len(value.class_order) != 2 or any(type(row) is not float or not 0 <= row <= 1 for row in value.predictions):
                raise ValueError("Stored binary probability shape differs.")
        elif (len(value.class_order) < 3 or any(type(row) is not list or len(row) != len(value.class_order)
                or any(type(item) is not float or not 0 <= item <= 1 for item in row)
                or not math.isclose(sum(row), 1.0, rel_tol=0, abs_tol=1e-8) for row in value.predictions)):
            raise ValueError("Stored multiclass probability shape differs.")
        return value, doc["created"]

    def _history(self, project_id, evidence):
        if not evidence.prediction_available:
            return []
        try:
            directory = self._predictions_dir(project_id)
        except FileNotFoundError:
            return []
        history = []
        for path in directory.glob("*.json"):
            if not _ID.fullmatch(path.stem):
                continue
            try:
                _, created = self._result(path, evidence)
            except _UNAVAILABLE:
                continue
            history.append({"id": path.stem, "created": created})
        return sorted(history, key=lambda item: item["created"], reverse=True)

    def details(self, project_id):
        """Only authenticated, aggregate, measured facts for the Studio view."""
        try:
            _, evidence = self.read(project_id)
            history = self._history(project_id, evidence)
        except _UNAVAILABLE:
            return None
        available = evidence.prediction_available
        details = {"assessment_verified": True,
                "assessment_status": "fixture_final_committed" if evidence.fixture_only else "app_owned_final_committed",
                "fixture_only": evidence.fixture_only, "synthetic": evidence.synthetic,
                "official_evaluation": evidence.official_evaluation,
                "provider_verified": False, "report": True, "fixture_prediction_available": evidence.fixture_prediction_available,
                "assessment_prediction_available": available,
                "report_formats": ["report", "markdown"] + (["template"] if available else []),
                "predictions": history, "assessment_result": {
                    "metric_id": evidence.metric_id, "lower_is_better": evidence.lower_is_better,
                    "rows": evidence.final.rows, "score": evidence.final.score,
                    "baseline_rule_id": evidence.baseline_rule_id, "baseline_score": evidence.final.baseline_score,
                    "baseline_gain": evidence.final.baseline_gain, "passed": evidence.final.passed,
                }}
        if type(evidence) is CombinedAppAssessmentEvidence:
            details.update(assessment_source_kind=evidence.assessment_source_kind,
                           assessment_source_rows={"full": evidence.full_source_rows,
                                                   "development": evidence.development_source_rows,
                                                   "outer_holdout": evidence.outer_holdout_rows})
        elif type(evidence) is AppAssessmentEvidence:
            details["assessment_source_kind"] = "separate-publisher-holdout"
        return details

    def report(self, project_id, kind):
        inputs, evidence = self.read(project_id)
        native = type(inputs) is AppAssessmentReportInputs
        prefix = "합성" if evidence.fixture_only else "앱평가"
        if type(evidence) is CombinedAppAssessmentEvidence:
            prefix = "단일원본분할_" + prefix
        if kind == "report":
            return (render_app_assessment_html if native else render_fixture_assessment_html)(inputs).encode(), "text/html", prefix + "평가보고서.html"
        if kind == "markdown":
            return (render_app_assessment_markdown if native else render_fixture_assessment_markdown)(inputs).encode(), "text/markdown", prefix + "평가보고서.md"
        if kind in ("template", "input_template.csv") and evidence.prediction_available:
            return (app_prediction_template if native else fixture_prediction_template)(inputs), "text/csv", prefix + "예측입력양식.csv"
        if type(kind) is str and _ID.fullmatch(kind) and evidence.prediction_available:
            directory = self._predictions_dir(project_id)
            value, _ = self._result(directory / (kind + ".json"), evidence)
            return self._csv(value), "text/csv", prefix + "예측결과.csv"
        raise ValueError("No such verified assessment publication.")

    @staticmethod
    def _csv(value):
        # Prefix class columns so a class label cannot be interpreted as a
        # spreadsheet formula. CSV carries explicit fixture identity per row.
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        if value.prediction_kind == "numeric_value":
            names = ["numeric_value"]
        elif value.prediction_kind == "positive_class_probability":
            names = ["positive_class_probability_" + json.dumps(value.class_order[1], ensure_ascii=False)]
        else:
            names = ["probability_" + json.dumps(label, ensure_ascii=False) for label in value.class_order]
        combined = type(value) is CombinedAppAssessmentPredictionResult
        source_fields = ["assessment_source_kind"] if combined else []
        writer.writerow(["fixture_only", *source_fields, "row", *names])
        for number, prediction in enumerate(value.predictions, 1):
            writer.writerow(["true" if value.fixture_only else "false",
                             *([value.assessment_source_kind] if combined else []),
                             number, *(prediction if isinstance(prediction, list) else [prediction])])
        return stream.getvalue().encode("utf-8")

    def predict(self, project_id, feature_csv):
        inputs, evidence = self.read(project_id)
        if type(feature_csv) is not bytes or not 0 < len(feature_csv) <= MAX_DATA_BYTES:
            raise ValueError("Require bounded label-free numeric CSV.")
        value = (predict_committed_app if type(inputs) is AppAssessmentReportInputs else predict_committed_fixture)(
            inputs, feature_csv)
        directory = self._predictions_dir(project_id, create=True)
        ident = uuid4().hex
        path = directory / (ident + ".json")
        record = json_bytes({"id": ident, "created": time(), "input_sha256": sha256(feature_csv),
                             "prediction": value.model_dump(mode="json")})
        if len(record) > _PREDICTION_BYTES:
            raise ValueError("Prediction result exceeds its bounded size.")
        # Random exclusive output; never overwrite another result. Prediction
        # is repeatable inference (not evaluation); no new final reservation.
        # A crash can leave an unreadable partial file, which is deliberately
        # not listed as a successful prediction.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(record)
            stream.flush()
            os.fsync(stream.fileno())
        parent_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        checked, _ = self._result(path, evidence)
        if checked != value:
            raise ValueError("Unable to verify the saved prediction output.")
        result = {"id": ident, "rows": len(value.predictions), "actions": None,
                "fixture_only": value.fixture_only, "synthetic": value.synthetic, "official_evaluation": value.official_evaluation,
                "provider_verified": False}
        if type(value) is CombinedAppAssessmentPredictionResult:
            result["assessment_source_kind"] = value.assessment_source_kind
        elif type(value) is AppAssessmentPredictionResult:
            result["assessment_source_kind"] = "separate-publisher-holdout"
        return result
