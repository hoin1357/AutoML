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
EVALUATOR_ERROR_CODES = FINAL_ERROR_CODES | frozenset({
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
        if self.error_code in FINAL_ERROR_CODES and self.stage != "final":
            self.error_code = "evaluator_protocol_failed"
        self.ledger_status = _known(ledger_status, LEDGER_STATES, "unknown")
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
                or value["ledger_status"] not in LEDGER_STATES or type(value["failure_receipt_recorded"]) is not bool
                or value["retry_permitted"] is not False):
            return cls(expected_stage, "evaluator_protocol_failed")
        return cls(value["stage"], value["error_code"], value["ledger_status"], value["failure_receipt_recorded"])
