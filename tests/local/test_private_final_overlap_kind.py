"""Synthetic-only checks for an optional private post-attempt diagnostic."""
from types import SimpleNamespace
import json

import pandas as pd
import pytest

from harness._artifact_io import sha256
from harness._pipeline_partition import PartitionOverlapError, _validate_deferred_external
from harness.evaluator_failure import FinalStageFailure, FinalEvaluationFailure, EvaluatorProcessFailure
from harness.evaluator_reservation import LedgerState
from harness.model_lab import declarative_sealed_receiver as receiver, declarative_source_vault as vault
from test_declarative_sealed_receiver import _case, _fail

pytestmark = pytest.mark.local_contract

_CANARY_ID = "invented-secret-id-712"
_CANARY_LABEL = "invented-label-631"
_CANARY_GROUP = "invented-group-398"
_CANARY_DATE = "2033-02-02"


def _sources(kind):
    # Adversarially obvious invented values must stay out of diagnostics.
    header = "id,group,origin,settled,x,y\n"
    row = f"{_CANARY_ID},{_CANARY_GROUP},{_CANARY_DATE},2033-02-03,1,{_CANARY_LABEL}\n"
    other = "invented-unrelated-row,other-group,2033-03-01,2033-03-02,2,distinct-label\n"
    development = (header + row).encode()
    recipe = SimpleNamespace(auxiliary_target_cols=(), row_id_col=None, group_col=None,
        static_ranking=False, chronological=False, split_mode="kfold", cohort_column=None,
        holdout_start=None, origin_col=None, target_on_col=None, target_maturity_days=None)
    if kind == "identical_content":
        held = development
    elif kind == "registered_row_ids":
        recipe.row_id_col = "id"
        held = (header + other.replace("invented-unrelated-row", _CANARY_ID)).encode()
    elif kind == "identical_rows":
        held = (header + other + row).encode()
    elif kind == "registered_groups":
        recipe.group_col = "group"
        recipe.split_mode = "group_kfold"
        held = (header + other.replace("other-group", _CANARY_GROUP)).encode()
    elif kind == "time_boundary":
        recipe.chronological = True
        recipe.split_mode = "chronological"
        recipe.cohort_column = recipe.origin_col = "origin"
        recipe.target_on_col = "settled"
        recipe.holdout_start = pd.Timestamp("2033-02-15", tz="UTC")
        held = (header + other.replace("2033-03-01", _CANARY_DATE)).encode()
    else:
        held = (header + other).encode()
    return development, held, recipe


@pytest.mark.parametrize("kind", ["identical_content", "registered_row_ids", "identical_rows",
    "registered_groups", "time_boundary"])
def test_exact_existing_overlap_gate_kind_and_generic_score_failure(monkeypatch, kind):
    development, held, recipe = _sources(kind)
    with pytest.raises(ValueError) as caught:
        _validate_deferred_external(development, held, recipe)
    assert type(caught.value) is PartitionOverlapError
    assert caught.value.overlap_kind == kind
    # The stock receiver may not reach all gate kinds on a supported static
    # official run (e.g. full-byte identity and time splits are already
    # constrained by admission). This tests its exact shared validator seam.
    monkeypatch.setattr(receiver, "prepare_frame", _fail)
    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    monkeypatch.setattr(receiver, "score_objective", _fail)
    with pytest.raises(FinalStageFailure) as error:
        receiver._score(held, development_csv=development, recipe=recipe, info={}, objective=None,
            model_bytes=b"unused", manifest=SimpleNamespace(holdout_sha256=sha256(held)), baseline_bytes=None)
    assert error.value.error_code == "final_source_overlap"
    assert error.value.overlap_kind == kind
    for value in (_CANARY_ID, _CANARY_LABEL, _CANARY_GROUP, _CANARY_DATE):
        assert value not in str(caught.value) and value not in str(error.value)


def test_schema_and_admissible_rows_are_not_reclassified_as_overlap(monkeypatch):
    development, held, recipe = _sources("disjoint")
    _validate_deferred_external(development, held, recipe)
    malformed = held.replace(b"settled", b"unknown_column")
    with pytest.raises(ValueError) as caught:
        _validate_deferred_external(development, malformed, recipe)
    assert type(caught.value) is ValueError
    monkeypatch.setattr(receiver, "prepare_frame", _fail)
    with pytest.raises(FinalStageFailure) as error:
        receiver._score(malformed, development_csv=development, recipe=recipe, info={}, objective=None,
            model_bytes=b"unused", manifest=SimpleNamespace(holdout_sha256=sha256(malformed)), baseline_bytes=None)
    assert error.value.error_code == "final_source_schema_invalid"
    assert error.value.overlap_kind is None
    assert FinalStageFailure("final_source_schema_invalid", overlap_kind="identical_rows").overlap_kind is None


@pytest.mark.parametrize("overlap,kind", [("id", "registered_row_ids"), ("group", "registered_groups"),
    ("row", "identical_rows"), (None, None)])
def test_optional_private_kind_only_after_spent_final_and_no_reopen(tmp_path, monkeypatch, overlap, kind):
    kwargs, final, _, normalized = _case(tmp_path, monkeypatch, overlap=overlap)
    frozen = kwargs["binding"].frozen(kwargs["manifest"])
    path = kwargs["result_path"].with_name(kwargs["result_path"].stem + ".failure.json")
    opened = []
    original = vault.open_committed_source

    def guard_open(**options):
        assert final.state(frozen) == LedgerState("reserved")
        assert not path.exists()
        opened.append(True)
        return original(**options)

    monkeypatch.setattr(vault, "open_committed_source", guard_open)
    monkeypatch.setattr(receiver, "predict_frozen", _fail)
    if kind is None:
        # Legacy or unknown typed overlap must not turn arbitrary strings into
        # a diagnostic category, and must remain a generic overlap failure.
        def legacy(*args, **options):
            raise PartitionOverlapError(_CANARY_ID, overlap_kind=_CANARY_LABEL)
        monkeypatch.setattr(receiver, "_validate_deferred_external", legacy)
    assert final.state(frozen) == LedgerState("unattempted")
    assert not path.exists()
    with pytest.raises(FinalEvaluationFailure) as caught:
        receiver.evaluate_sealed_fixture_final(**kwargs)
    error = caught.value
    assert error.error_code == "final_source_overlap"
    assert error.ledger_status == "closed_without_result" and error.failure_receipt_recorded
    assert final.state(frozen) == LedgerState("closed_without_result") and opened == [True]
    assert not kwargs["result_path"].exists()
    raw = path.read_bytes()
    # Exact safe receipt: no row count, value, ID, metric or extra exception text.
    expected = {"schema_version": "sealed-final-failure.v1", "phase": "holdout", "error_code": "final_source_overlap",
        "ledger_status": "closed_without_result", "retry_permitted": False, "fixture_only": True,
        "score_committed": False, "final_binding_sha256": kwargs["binding"].digest(),
        "custody_binding_sha256": kwargs["custody"].binding_sha256(frozen)}
    if kind is not None:
        expected["overlap_kind"] = kind
    assert json.loads(raw) == expected
    assert _CANARY_ID not in raw.decode() and _CANARY_LABEL not in raw.decode()
    assert normalized not in raw and _CANARY_ID not in str(error)
    ipc = EvaluatorProcessFailure("final", error.error_code, error.ledger_status, error.failure_receipt_recorded)
    assert ipc.envelope() == {"status": "failed", "stage": "final", "error_code": "final_source_overlap",
        "ledger_status": "closed_without_result", "failure_receipt_recorded": True, "retry_permitted": False}
    # IPC and diagnostics are not new score tickets.
    with pytest.raises(ValueError, match="already spent"):
        receiver.evaluate_sealed_fixture_final(**kwargs)
    assert opened == [True] and path.read_bytes() == raw
