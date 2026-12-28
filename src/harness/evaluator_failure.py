"""Fixed technical evaluator failure vocabulary, safe to pass across app IPC.

No protected values, exception text, paths, labels or scores are encoded.
A failure receipt never grants another evaluation or proves a score exists.
"""
FINAL_ERROR_CODES = frozenset({
    "final_sealed_read_failed", "final_vault_open_failed", "final_source_binding_mismatch",
    "final_source_overlap", "final_source_schema_invalid", "final_feature_preparation_failed",
    "final_candidate_inference_failed", "final_baseline_inference_failed", "final_metric_failed",
    "final_scoring_failed", "final_result_assembly_failed", "final_result_storage_failed",
    "final_result_commit_unconfirmed",
})
# Archive intake failure details are source-custody states, not C/final
# evaluation states. Codes are phase-scoped and carry no protected content.
ARCHIVE_ACQUIRE_ERROR_CODES = frozenset({
    "archive_acquire_metadata_rejected", "archive_acquire_preflight_failed",
    "archive_acquire_deadline_exhausted", "archive_acquire_reservation_failed",
    "archive_acquire_fetch_http", "archive_acquire_fetch_timeout",
    "archive_acquire_fetch_transport", "archive_acquire_fetch_contract", "archive_acquire_fetch_failed",
    "archive_acquire_body_protocol", "archive_acquire_normalization_header",
    "archive_acquire_normalization_encoding", "archive_acquire_normalization_shape",
    "archive_acquire_normalization_checksum", "archive_acquire_normalization_format",
    "archive_acquire_normalization_failed", "archive_acquire_date_invalid",
    # Older receipts do not distinguish the next two cases. Preserve their
    # original ambiguous code; never reopen a source to refine a diagnostic.
    "archive_acquire_date_format_invalid", "archive_acquire_date_coverage_invalid",
    "archive_acquire_identity_invalid", "archive_acquire_partition_shape",
    "archive_acquire_partition_invalid", "archive_acquire_search_numeric_invalid",
    "archive_acquire_partition_failed", "archive_acquire_seal_failed",
    "archive_acquire_storage_failed", "archive_acquire_commit_unconfirmed",
    "archive_acquire_release_failed", "archive_acquire_ipc_failed",
})
ARCHIVE_SOURCE_LEDGER_STATES = frozenset({
    "unattempted", "reserved", "closed_without_receipt", "committed", "unknown",
})
# Static combined diagnostics use their own namespace; archive, separated
# input, and judge failures cannot masquerade as a static acquisition result.
COMBINED_ACQUIRE_ERROR_CODES = frozenset("combined_acquire_" + suffix for suffix in (
    "metadata_rejected", "preflight_failed", "deadline_exhausted", "reservation_failed",
    "fetch_http", "fetch_timeout", "fetch_transport", "fetch_contract", "fetch_failed",
    "normalization_header", "normalization_encoding", "normalization_shape", "normalization_checksum",
    "normalization_format", "normalization_failed", "partition_identity", "partition_overlap",
    "partition_shape", "partition_schema", "partition_failed", "seal_failed", "storage_failed",
    "commit_unconfirmed", "release_failed", "ipc_failed",
))
_SOURCE_ACQUIRE_ERROR_CODES = ARCHIVE_ACQUIRE_ERROR_CODES | COMBINED_ACQUIRE_ERROR_CODES
EVALUATOR_ERROR_CODES = FINAL_ERROR_CODES | _SOURCE_ACQUIRE_ERROR_CODES | frozenset({
    "evaluator_startup_failed", "evaluator_acquire_failed", "evaluator_confirm_failed",
    "evaluator_final_pre_reservation_failed", "evaluator_protocol_failed",
    "evaluator_response_lost", "evaluator_response_timeout", "evaluator_unavailable",
})
# A bounded *private* post-attempt detail for the existing generic overlap
# failure. This never enters a research packet or changes the IPC vocabulary.
OVERLAP_KINDS = frozenset({
    "identical_content", "registered_row_ids", "identical_rows",
    "registered_groups", "time_boundary",
})


def safe_overlap_kind(value):
    return value if type(value) is str and value in OVERLAP_KINDS else None


EVALUATOR_STAGES = frozenset({"startup", "acquire", "confirm", "final", "unknown"})
LEDGER_STATES = frozenset({"unattempted", "reserved", "closed_without_result", "committed", "unknown"})


def _known(value, choices, fallback):
    return value if type(value) is str and value in choices else fallback


class FinalStageFailure(ValueError):
    """Internal stage marker; replaces the original exception without its data."""
    def __init__(self, code, *, overlap_kind=None):
        self.error_code = _known(code, FINAL_ERROR_CODES, "final_scoring_failed")
        self.overlap_kind = (safe_overlap_kind(overlap_kind)
                             if self.error_code == "final_source_overlap" else None)
        super().__init__(self.error_code)


class FinalEvaluationFailure(ValueError):
    """The final reservation is spent, but no new score is asserted."""
    def __init__(self, code, ledger_status, receipt_recorded):
        self.error_code = _known(code, FINAL_ERROR_CODES, "final_scoring_failed")
        self.ledger_status = _known(ledger_status, LEDGER_STATES, "unknown")
        self.failure_receipt_recorded = receipt_recorded is True
        super().__init__("Sealed final evaluation failed; reservation consumed (" + self.error_code + ").")


class EvaluatorProcessFailure(RuntimeError):
    """Typed app-worker failure from the trusted evaluator/bridge."""
    def __init__(self, stage, code, ledger_status="unknown", receipt_recorded=False):
        self.stage = _known(stage, EVALUATOR_STAGES, "unknown")
        self.error_code = _known(code, EVALUATOR_ERROR_CODES, "evaluator_protocol_failed")
        if ((self.error_code in FINAL_ERROR_CODES and self.stage != "final")
                or (self.error_code in _SOURCE_ACQUIRE_ERROR_CODES and self.stage != "acquire")):
            self.error_code = "evaluator_protocol_failed"
        states = ARCHIVE_SOURCE_LEDGER_STATES if (self.stage == "acquire"
            and self.error_code in _SOURCE_ACQUIRE_ERROR_CODES) else LEDGER_STATES
        self.ledger_status = _known(ledger_status, states, "unknown")
        self.failure_receipt_recorded = receipt_recorded is True
        super().__init__("App evaluator failed at " + self.stage + " (" + self.error_code + "); no automatic retry.")

    def envelope(self):
        return {"status": "failed", "stage": self.stage, "error_code": self.error_code,
            "ledger_status": self.ledger_status, "failure_receipt_recorded": self.failure_receipt_recorded,
            "retry_permitted": False}

    @classmethod
    def from_envelope(cls, value, expected_stage):
        fields = {"status", "stage", "error_code", "ledger_status", "failure_receipt_recorded", "retry_permitted"}
        if (type(value) is not dict or set(value) != fields or value["status"] != "failed"
                or value["stage"] != expected_stage or type(value["error_code"]) is not str
                or value["error_code"] not in EVALUATOR_ERROR_CODES or type(value["ledger_status"]) is not str
                or (value["error_code"] in _SOURCE_ACQUIRE_ERROR_CODES and expected_stage != "acquire")
                or value["ledger_status"] not in (
                    ARCHIVE_SOURCE_LEDGER_STATES if expected_stage == "acquire"
                    and value["error_code"] in _SOURCE_ACQUIRE_ERROR_CODES else LEDGER_STATES)
                or type(value["failure_receipt_recorded"]) is not bool
                or value["retry_permitted"] is not False):
            return cls(expected_stage, "evaluator_protocol_failed")
        return cls(value["stage"], value["error_code"], value["ledger_status"], value["failure_receipt_recorded"])
