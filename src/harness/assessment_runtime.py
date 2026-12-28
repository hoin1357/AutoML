"""Application's prospective Studio worker entry point.

The trusted host supplies the claimed app scope and a private evaluator client.
All research decisions and measurements are made through the existing app
harness, not this launcher. No provider fallback, fixture promotion, or replay.
"""
from pathlib import Path


def run_assessment(*, project, claim, session, evaluator, root=None):
    from .assessment_worker import run_assessment_intake_and_search
    from .model_lab.declarative_app_assessment import run_app_owned_assessment

    search = run_assessment_intake_and_search(project, claim, session, root=root)
    if not search.ready_for_freeze_choice():
        return 1
    final = run_app_owned_assessment(search, claim, session, evaluator,
                                     output_dir=Path(project) / "run" / "08_assessment")
    # Only the verified evaluator publication establishes a committed result.
    # A held/declined/unavailable assessment doesn't get a completion label.
    return 0 if final.get("status") == "assessment_completed" else 1
