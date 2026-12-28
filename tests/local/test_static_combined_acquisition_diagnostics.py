"""Invented static intake failures only: fresh stores, no network or scoring."""
from dataclasses import replace
import json
from urllib.error import HTTPError, URLError

import pytest

from harness._artifact_io import json_bytes
from harness.admission_progress import (
    archive_acquisition_journal_reason, combined_acquisition_journal_reason, public_admission_reason,
)
from harness.combined_admission_runtime import CombinedAdmissionRuntime
from harness.evaluator_failure import COMBINED_ACQUIRE_ERROR_CODES, EvaluatorProcessFailure
from harness.model_lab import app_evaluator_process as process, declarative_source_intake as intake
from test_app_evaluator_process import provision
from test_verified_combined_evaluator import _settled, _pins, _host, _child_call, _invented_body
from test_studio_combined_fixture_e2e import _prebody, _rows, _invented_card, ROOT
from test_studio_combined_admission import _client, _unlock, _begin, _host as _studio_host

_PRIVATE = "INVENTED_SECRET_PATH_AND_CELL_DO_NOT_DISCLOSE"


def test_bounded_codes_public_only_on_static_acquisition():
    for code in COMBINED_ACQUIRE_ERROR_CODES:
        for state in ("unattempted", "reserved", "closed_without_receipt", "committed", "unknown"):
            error = EvaluatorProcessFailure("acquire", code, state, True)
            encoded = combined_acquisition_journal_reason(error)
            public = public_admission_reason("failed", encoded)
            assert public["reason"] == code and public["reason_message"]
            assert public["acquisition_failure"] == {
                "stage": "acquire", "error_code": code, "ledger_status": state,
                "failure_receipt_recorded": True, "retry_permitted": False}
            assert "acquisition_failure" not in public_admission_reason("failed", encoded, archive=True)
            assert archive_acquisition_journal_reason(error) == "acquiring_failed"
            assert combined_acquisition_journal_reason(
                EvaluatorProcessFailure("confirm", code, state)) == "acquiring_failed"
    assert combined_acquisition_journal_reason(ValueError(_PRIVATE)) == "acquiring_failed"
    for change in ({"error_code": _PRIVATE}, {"ledger_status": _PRIVATE}, {"retry_permitted": True}):
        doc = json.loads(encoded)
        doc["failure"].update(change)
        view = public_admission_reason("failed", json_bytes(doc).decode())
        assert "acquisition_failure" not in view and _PRIVATE not in json.dumps(view)
    # No reinterpretation of an old unclassified failure.
    assert "acquisition_failure" not in public_admission_reason("failed", "acquiring_failed")


@pytest.mark.parametrize("kind,code", [
    ("http", "fetch_http"), ("timeout", "fetch_timeout"), ("transport", "fetch_transport"),
    ("redirect", "fetch_contract"), ("other", "fetch_failed"),
    ("columns", "normalization_shape"), ("encoding", "normalization_encoding"),
    ("quote", "normalization_format"), ("duplicate", "partition_identity"),
])
def test_failure_after_reserve_spends_exactly_once_without_releasing_dev(tmp_path, monkeypatch, kind, code):
    # Actual-mode adapter is patched before entry. Only invented bytes passed
    # through the callback; a repeated source must not even call it.
    case, _ = _settled(tmp_path, mock_actual=True)
    args = _host(tmp_path, case)
    ledger, source = args["intake_ledger"], case["source"]
    calls = []
    def fetch(locator, *, deadline_monotonic):
        calls.append(True)
        assert ledger.state_combined(source, **_pins(case)).status == "reserved"
        if kind == "http": raise HTTPError(locator, 500, _PRIVATE, {}, None)
        if kind == "timeout": raise URLError(TimeoutError(_PRIVATE))
        if kind == "transport": raise URLError(_PRIVATE)
        if kind == "other": raise RuntimeError(_PRIVATE)
        if kind == "redirect": return b"x", _PRIVATE
        if kind == "columns": return _PRIVATE.encode(), locator
        if kind == "encoding": return b"\xff" + _PRIVATE.encode(), locator
        if kind == "quote": return b'"' + _PRIVATE.encode(), locator
        rows = _invented_body().splitlines()
        rows[1] = rows[0]
        return b"\n".join(rows) + b"\n", locator
    monkeypatch.setattr(intake, "_fetch_exact", fetch)
    with pytest.raises(intake.CombinedAcquisitionRejected) as error:
        intake.acquire_approved_combined_source(**args)
    assert error.value.error_code == "combined_acquire_" + code and _PRIVATE not in str(error.value)
    assert ledger.state_combined(source, **_pins(case)).status == "closed_without_receipt"
    assert not args["sealed_destination"].exists()
    with pytest.raises(intake.CombinedAcquisitionRejected) as spent:
        intake.acquire_approved_combined_source(**args)
    assert spent.value.error_code == "combined_acquire_reservation_failed" and calls == [True]


@pytest.mark.parametrize("fault,expected,state", [
    ("metadata", "metadata_rejected", "unattempted"), ("deadline", "deadline_exhausted", "unattempted"),
    ("response_lost", "ipc_failed", "committed"), ("bad_release", "release_failed", "committed"),
])
def test_hardened_child_and_lost_delivery_use_only_exact_ledger_metadata(tmp_path, monkeypatch, fault, expected, state):
    root, registry, ledger, conf, final = provision(tmp_path)
    case, _ = _settled(tmp_path)
    pins = _pins(case)
    if fault == "metadata":
        case["accepted_goal"] = _PRIVATE
    if fault == "deadline":
        case["planning_deadline_monotonic"] = 0.
    original = process._exchange
    calls = []
    def exchange(pipe, command, timeout):
        calls.append(command["command"])
        result = original(pipe, command, timeout)
        if command["command"] == "acquire_combined_verified_fixture":
            if fault == "response_lost":
                raise EvaluatorProcessFailure("acquire", "evaluator_response_lost")
            if fault == "bad_release":
                result["development"] = _PRIVATE
        return result
    monkeypatch.setattr(process, "_exchange", exchange)
    with process.AppEvaluatorProcess(root/"child", registry, fixture_only=True) as child:
        with pytest.raises(EvaluatorProcessFailure) as error:
            _child_call(child, case)
        failure = error.value
        assert not child._process.is_alive()
    assert calls.count("acquire_combined_verified_fixture") == 1
    assert ledger.state_combined(case["source"], **pins).status == state
    assert failure.error_code == "combined_acquire_" + expected
    assert failure.ledger_status == state and failure.failure_receipt_recorded
    assert not failure.envelope()["retry_permitted"] and _rows(conf) == _rows(final) == 0
    doc = json.loads((root/"child"/"combined_acquisition.failure.json").read_bytes())
    assert doc == {"schema_version": "combined-source-acquisition-failure.v1", "phase": "acquire",
        "error_code": failure.error_code, "ledger_status": state, "fixture_only": True, "retry_permitted": False}
    assert _PRIVATE not in json.dumps(doc) and case["source"].locator not in json.dumps(doc)


def test_static_studio_records_actual_fixture_rejection_and_reopens_without_retry(tmp_path):
    directory, registry, card = _studio_host(tmp_path)
    _, proposal = _invented_card()
    # Repeated observation key, but valid headerless CSV and exact expected row count.
    rows = card.fixture_bytes.splitlines()
    rows[1] = rows[0]
    card = replace(card, fixture_bytes=b"\n".join(rows)+b"\n")
    runtime = CombinedAdmissionRuntime(directory, registry, sources=(card,), initialize=True, root=ROOT)
    with _client(tmp_path, registry, runtime) as client:
        _unlock(client)
        source, = client.get("/api/combined-sources").json()["sources"]
        ident, route, body = _begin(client, source)
        view, requests = _prebody(client, ident, directory, card, [proposal])
        assert view["status"] == "failed" and view["project_id"] is None and len(requests) == 1
        assert view["calls_consumed"] == 1 and view["official_evaluation_authorized"] is False
        assert view["acquisition_failure"] == {"stage": "acquire", "error_code": "combined_acquire_partition_identity",
            "ledger_status": "closed_without_receipt", "failure_receipt_recorded": True, "retry_permitted": False}
        assert view["reason"] == view["acquisition_failure"]["error_code"] and view["reason_message"]
        assert client.post(route, json=body).status_code == 409
    reopened = CombinedAdmissionRuntime(directory, registry, sources=(card,), root=ROOT)
    assert reopened.status(ident) == view and reopened.cards()[0]["available"] is False
    intake_ledger, conf, final = registry._ledgers()
    assert _rows(intake_ledger, "intakes") == 1 and _rows(conf) == _rows(final) == 0


@pytest.mark.parametrize("fault,code,status,fetch_count", [
    ("preflight", "preflight_failed", "unattempted", 0),
    ("reserve_reply", "reservation_failed", "reserved", 0),
    ("seal", "seal_failed", "closed_without_receipt", 1),
    ("persist", "storage_failed", "closed_without_receipt", 1),
    ("commit_reply", "commit_unconfirmed", "committed", 1),
    ("verify", "commit_unconfirmed", "committed", 1),
])
def test_internal_stage_and_custody_remain_distinct(tmp_path, monkeypatch, fault, code, status, fetch_count):
    case, _ = _settled(tmp_path, mock_actual=True)
    args = _host(tmp_path, case)
    ledger = args["intake_ledger"]
    calls = []
    def fetch(locator, *, deadline_monotonic):
        calls.append(True)
        assert ledger.state_combined(case["source"], **_pins(case)).status == "reserved"
        return _invented_body(), locator
    def fail(*args, **kwargs):
        raise OSError(_PRIVATE)
    monkeypatch.setattr(intake, "_fetch_exact", fetch)
    if fault == "preflight": monkeypatch.setattr(intake, "_preflight_destination", fail)
    elif fault == "seal": monkeypatch.setattr(intake, "seal_combined_source", fail)
    elif fault == "persist": monkeypatch.setattr(intake, "_store_sealed", fail)
    elif fault in ("reserve_reply", "commit_reply"):
        name = "reserve_combined" if fault == "reserve_reply" else "commit_combined"
        original = getattr(ledger, name)
        def lose_reply(*a, **kw):
            original(*a, **kw)
            fail()
        monkeypatch.setattr(ledger, name, lose_reply)
    else: monkeypatch.setattr(ledger, "verify_combined_receipt", fail)
    with pytest.raises(intake.CombinedAcquisitionRejected) as err:
        intake.acquire_approved_combined_source(**args)
    assert err.value.error_code == "combined_acquire_" + code and _PRIVATE not in str(err.value)
    assert ledger.state_combined(case["source"], **_pins(case)).status == status
    assert len(calls) == fetch_count
