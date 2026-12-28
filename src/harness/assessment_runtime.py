"""Application's prospective Studio worker entry point.

The trusted host supplies the claimed app scope and a private evaluator client.
All research decisions and measurements are made through the existing app
harness, not this launcher. No provider fallback, fixture promotion, or replay.
"""
from pathlib import Path


# A private return value, not the subprocess exit code or publication proof.
DEVELOPMENT_REPORT_WRITTEN = 2


def run_assessment(*, project, claim, session, evaluator, root=None):
    from .assessment_worker import AssessmentSearchResult, run_assessment_intake_and_search
    from .model_lab.declarative_app_assessment import run_app_owned_assessment

    search = run_assessment_intake_and_search(project, claim, session, root=root)
    if (type(search) is AssessmentSearchResult and search.status == "search_only"
            and search.development_receipt_sha256 is not None):
        # A private worker status/digest is not proof. Confirm this claim's
        # exclusive host anchor; never invoke the evaluator for this branch.
        from .studio_development_publication import verified_search_report_terminal
        return DEVELOPMENT_REPORT_WRITTEN if verified_search_report_terminal(project, claim, search) else 1
    if not search.ready_for_freeze_choice():
        return 1
    final = run_app_owned_assessment(search, claim, session, evaluator,
                                     output_dir=Path(project) / "run" / "08_assessment")
    # Only a successfully committed, independently checked DEVELOPMENT receipt
    # can produce this distinct terminal. A legacy stop (including after
    # Confirmation), a status word, or an empty report is not sufficient.
    if (final.get("development_report_verified") is True
            and final.get("status") in ("report", "hold", "separate_study")
            and final.get("official_evaluation") is False and "confirmation" not in final):
        return DEVELOPMENT_REPORT_WRITTEN
    # Only the verified evaluator publication establishes a scored result.
    return 0 if final.get("status") == "assessment_completed" else 1
