"""Publish a local, allowlisted view of the latest live pipeline for docs/dashboard.html."""

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import time_ns

from ._append_ledger import ledger_lock
from ._artifact_io import json_bytes, read_artifact_bytes, read_json, write_atomic_bytes


_PREFIX = b"window.AutoMLRun = "
_STAGES = ("reserve_data", "intake", "build_package", "design_splits", "search_eda",
           "design_run", "holdout", "study_decision", "customer_report")
_SCHEMAS = ("CustomerTurn", "ConsultationStep", "OntologyProposal", "SplitPlanProposal",
            "SearchEDATurn", "CandidateDesignTurn", "DeclarativeDevDesignTurn", "StudyDecision")
_VERDICTS = ("deploy_ml", "deploy_rule", "hold_needs_data_or_enrichment")
_OUTCOMES = (*_VERDICTS, "running", "failed", "declined", "rule_first", "blocked_needs_data", "pending_operations", "search_only",
             "grouped_preview_only", "evaluation_criteria_unresolved", "needs_enrichment", "ready_for_holdout",
             "confirmation_failed", "confirmation_interrupted", "runtime_exhausted",
             "token_budget_exhausted", "research_budget_exhausted", "no_qualified_candidate", "transport_failed")
_OFFICIAL = "OFFICIAL_HOLDOUT_SCORED"
_active = ContextVar("dashboard_run", default=None)


def _counts(source, fields):
    return {key: value for key in fields if type(value := source.get(key)) is int and value >= 0}


def _usage(source):
    return {"tokens": None, **_counts(source, ("calls", "tokens", "known_tokens", "failed_calls",
                                               "unknown_usage_calls"))}


def _add_results(snapshot, summary, output):
    if snapshot["status"] == "grouped_preview_only":
        snapshot["grouped_preview"] = _counts(summary.get("grouped_preview", {}),
                                              ("row_count", "unit_count", "repeated_row_count"))
        snapshot["holdout"] = {"status": "skipped", "reason": "grouped_source_freshness_unverified"}
        return
    run = output / "07_design_run"
    if stage := snapshot["stages"].get("design_run"):
        file = "design_result.json" if stage["status"] == "completed" else "orchestration_state.json"
        with suppress(Exception):
            stage.update(_counts(read_json(run / file), ("turns", "candidate_attempts", "screen_attempts",
                                                        "failed_attempts")))
    if (status := summary.get("holdout", {}).get("status")) not in ("skipped", _OFFICIAL):
        return
    holdout = snapshot["holdout"] = {"status": status}
    if status != _OFFICIAL:
        return
    if (verdict := summary.get("deployment_recommendation")) in _VERDICTS:
        snapshot["deployment_recommendation"] = verdict
    # Never follow a path supplied by an imported summary.
    folder = {"deploy_ml": "confirmation", "deploy_rule": "rule_evaluation"}.get(
        summary.get("pre_holdout_recommendation"))
    if folder:
        with suppress(Exception):
            from .model_lab._referee_metrics import METRIC_REGISTRY

            receipt = read_json(run / folder / "holdout.json")
            name = receipt["primary_metric"]
            if receipt["status"] == _OFFICIAL and name in METRIC_REGISTRY:
                holdout["primary_metric"] = name
                baseline = receipt.get("strongest_baseline_result", {})
                for key, result in (("score", receipt), ("baseline_score", baseline)):
                    value = result.get("metrics", {}).get(name)
                    if type(value) in (int, float) and math.isfinite(value):
                        holdout[key] = value


def _snapshot(summary, output, failed):
    usage = summary["llm_usage"]
    stages = {}
    for name, step in summary["stages"].items():
        if name not in _STAGES or step["status"] not in ("running", "completed", "failed"):
            continue
        status = "failed" if failed and step["status"] == "running" else step["status"]
        stages[name] = {"status": status, "llm_usage": _usage(step["llm_usage"])}
        if name == "holdout" and step.get("evaluation_status") in ("skipped", _OFFICIAL):
            stages[name]["evaluation_status"] = step["evaluation_status"]
    snapshot = {
        "schema_version": "pipeline-summary.v1", "stages": stages,
        "status": "failed" if failed or summary["status"] not in _OUTCOMES else summary["status"],
        "llm_usage": {"total": _usage(usage["total"]), "by_schema": {
            key: _usage(value) for key, value in usage["by_schema"].items() if key in _SCHEMAS
        }},
    }
    _add_results(snapshot, summary, output)
    return snapshot


@dataclass
class _Run:
    root: Path
    output: Path
    summary: dict
    started_at: int | None = None

    def publish(self, *, failed=False, updated_at=None):
        path = self.root / "var" / "dashboard" / "run.js"
        snapshot = _snapshot(self.summary, self.output, failed)
        with ledger_lock(path):
            latest = 0
            with suppress(FileNotFoundError, ValueError, KeyError, TypeError, OverflowError):
                previous = read_artifact_bytes(path, limit=65536).removeprefix(_PREFIX).rstrip(b";\r\n")
                latest = int(json.loads(previous)["started_at"])
            if self.started_at is None:
                # Allocate the start time under the writer lock, including same-ms starts.
                self.started_at = max(time_ns() // 1_000_000, latest + 1)
            elif self.started_at < latest:
                return False
            snapshot.update(started_at=self.started_at, updated_at=updated_at or max(
                self.started_at, time_ns() // 1_000_000))
            write_atomic_bytes(path, _PREFIX + json_bytes(snapshot) + b";\n")
        return True


def publish_run(summary_path: Path, *, root: Path) -> bool:
    """Import one existing pipeline_summary.json, unless a newer run is already visible."""
    summary_path = Path(summary_path)
    summary = read_json(summary_path)
    if summary.get("schema_version") != "pipeline-summary.v1":
        raise ValueError("Expected a pipeline-summary.v1 file.")
    output = summary_path.parent
    updated = summary_path.stat().st_mtime_ns
    started = getattr(output.stat(), "st_birthtime_ns", None)
    if started is None:
        started = output.stat().st_ctime_ns if os.name == "nt" else updated
    return _Run(Path(root), output, summary, min(started, updated) // 1_000_000).publish(
        updated_at=updated // 1_000_000)


def begin(root, output, summary, service_client):
    # Test transports and offline replays must not displace the user's last live run.
    with suppress(Exception):
        if (os.getenv("PYTEST_CURRENT_TEST") or not getattr(service_client, "live", False)
                or not (root / "docs" / "dashboard.html").is_file()):
            return
        _active.set(_Run(root, output, summary))
        update()
        from ._dashboard_sources import export_sources

        export_sources(root)


def update(*, failed=False):
    # This secondary view must never affect execution, billing, or artifact writes.
    with suppress(Exception):
        run = _active.get()
        if run and not run.publish(failed=failed):
            _active.set(None)  # A newer pipeline has taken over the dashboard.


@contextmanager
def monitor():
    """Isolate concurrent and nested runs and cover errors outside stage contexts."""
    token = _active.set(None)
    try:
        yield
    except BaseException:
        update(failed=True)
        raise
    else:
        update()
    finally:
        _active.reset(token)
