"""Portable carrier entry checks, not a provider, hosted fit or live transport test."""

from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import hosted_dot_uci_source as origin
import hosted_dot_studio_worker as worker


def test_stage_exact_member_without_unpacking_or_replacing(monkeypatch, tmp_path):
    import hashlib

    raw = b"synthetic workbook bytes"
    fake = tmp_path / "publisher.zip"
    with ZipFile(fake, "w") as book:
        for name in origin._ARCHIVE_MEMBERS:
            book.writestr(name, raw if name == origin.WORKBOOK_MEMBER else b"")
    monkeypatch.setattr(origin, "ZIP_BYTES", fake.stat().st_size)
    monkeypatch.setattr(origin, "ZIP_SHA256", hashlib.sha256(fake.read_bytes()).hexdigest())
    monkeypatch.setattr(origin, "XLSX_BYTES", len(raw))
    monkeypatch.setattr(origin, "XLSX_SHA256", hashlib.sha256(raw).hexdigest())
    dest = tmp_path / origin.XLSX_NAME
    assert origin.stage(dest, archive=fake) == origin.approve_source(dest) == dest
    assert dest.read_bytes() == raw
    assert not (tmp_path / "DryBeanDataset").exists()
    with pytest.raises(FileExistsError):
        origin.stage(dest, archive=fake)
    monkeypatch.setattr(origin, "ZIP_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="identity changed"):
        origin.stage(tmp_path / origin.XLSX_NAME, archive=fake)
    assert dest.read_bytes() == raw


def test_failed_or_incomplete_run_cannot_claim_a_report(tmp_path):
    import json

    project = tmp_path / "case"
    folder = project / "run" / "08_report"
    folder.mkdir(parents=True)
    for kind in ("html", "md", "json"):
        (folder / ("customer_report." + kind)).write_text("fixture", encoding="utf-8")
    (project / "state.json").write_text('{"status":"cancelled"}', encoding="utf-8")
    run = {
        "status": "search_only", "holdout": {"status": "skipped", "reason": "disabled"},
        "stages": {"design_run": {"outcome": "search_only"}, "customer_report": {"status": "completed"}},
    }
    pipe = project / "run" / "pipeline_summary.json"
    pipe.write_text(json.dumps(run), encoding="utf-8")
    assert worker._verdict(project, awaiting_user=True) == ("stopped", False, "awaiting_user")
    assert worker._verdict(project) == ("stopped", False, "report")
    (folder / "customer_report.json").write_text(json.dumps({"recommendation_code": "search_only",
         "holdout_scored": False, "deployment_recommendation": None}), encoding="utf-8")
    assert worker._verdict(project) == ("stopped", True, "report")  # durable report before cancellation
    (project / "state.json").write_text('{"status":"completed"}', encoding="utf-8")
    assert worker._verdict(project) == ("reported", True, "report")
    run["holdout"]["status"] = "completed"
    pipe.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation"):
        worker._verdict(project)


def test_app_input_identity_and_disabled_official_policy_are_required(tmp_path, monkeypatch):
    import json

    meta = {
        "provider": "dot_assisted", "search_only": True, "public_research": False,
        "model": "gpt-6.2-astra", "effort": "ultra", "max_tokens": None,
        "profile": {"rows": origin.APP_ROWS, "columns": list(origin.APP_HEADER),
                    "warnings": ["첫 데이터 시트 ‘Dry_Beans_Dataset’만 사용합니다."]},
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(worker, "file_digest", lambda *_args, **_kw: origin.STUDIO_INPUT_SHA256)
    worker._verify_application_input(tmp_path)
    meta["search_only"] = False
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="approved workbook"):
        worker._verify_application_input(tmp_path)


@pytest.mark.parametrize("case", ["exact", "stale", "decline", "no-authorization", "clarification"])
def test_operator_only_affirms_the_signed_exact_waiting_offer_once(case, tmp_path, monkeypatch):
    detail = {"id": tmp_path.name, "status": "waiting", "offer": case != "clarification",
              "provider": "dot_assisted", "search_only": True, "turn": 2,
              "messages": [{"role": "assistant", "text": "앱이 표시한 조건"}]}
    monkeypatch.setattr(worker, "_read_object", lambda _: {"status": "waiting"})
    posted = []
    exchanges = []

    class Studio:
        def project_status(self):
            return detail

        def reply_to_offer(self, turn):
            posted.append(turn)

    class Carrier:
        def operator_reply(self, **claims):
            exchanges.append(claims)
            if case == "stale":
                detail["messages"] = [{"role": "assistant", "text": "문구가 바뀌었어요"}]
            return "decline" if case == "decline" else "accept"

    op = worker._OperatorOffer(Studio(), Carrier(), tmp_path, 0 if case == "no-authorization" else 1, 1080)
    assert op.on_idle(lambda: False) is (case == "exact")
    assert posted == ([2] if case == "exact" else [])
    assert len(exchanges) == (0 if case in {"no-authorization", "clarification"} else 1)
    if posted:
        assert exchanges[0]["offer_utf8"].decode() == "앱이 표시한 조건"
        assert op.on_idle(lambda: False) is False
        assert posted == [2]  # permit at most one signed affirmative POST


def test_search_evidence_checks_real_anchor_without_executing_the_fixture(tmp_path, monkeypatch):
    from hashlib import sha256
    import json
    from harness.model_lab import referee

    run = tmp_path / "run"
    report = run / "08_report"
    design = run / "07_design_run"
    report.mkdir(parents=True)
    design.mkdir()
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "synthetic-ledger"))
    report_bytes = b'{"something":"development report fixture"}'
    (report / "customer_report.json").write_bytes(report_bytes)
    selected = "candidate-" + "1" * 24
    bundle = design / "bundles" / selected
    bundle.mkdir(parents=True)
    program = b"never executed"
    source_digest = sha256(program).hexdigest()
    (bundle / "candidate_pipeline.py").write_bytes(program)
    (bundle / "bundle_manifest.json").write_text(json.dumps({"bundle_id": selected, "source_sha256": source_digest}),
                                                encoding="utf-8")
    search = {"stage": "search", "primary_metric": "accuracy", "folds": [
        {"fold_id": "f1", "metrics": {"accuracy": .9}}, {"fold_id": "f2", "metrics": {"accuracy": .8}},
    ]}
    relative = f"search/{selected}"
    referee._commit_run(design / relative, {"report.json": json.dumps(search).encode(),
                                           "recipe.json": b"{}", "candidate_pipeline.py": program})
    journal = {
        "selected_bundle_id": selected,
        "candidates": [
            {"bundle_id": selected, "evaluation_status": "completed", "search_run": relative,
             "source_sha256": source_digest},
            {"bundle_id": "pending", "evaluation_status": "reserved"},
        ],
        "screened_candidates": [{"bundle_id": "screen", "evaluation_status": "completed"}],
    }
    state_file = design / "orchestration_state.json"
    state_file.write_text(json.dumps(journal), encoding="utf-8")
    stages = {"stages": {"design_run": {"selected_bundle_id": selected}}}
    search_evidence = worker._search_evidence(tmp_path, stages)
    assert search_evidence == {"completed_search_fits": 1, "completed_search_folds": 2,
                               "selected_candidate": True, "last_search_attempt": "reserved"}
    assert worker._report_evidence(tmp_path, search_evidence) == {
        "report_sha256": sha256(report_bytes).hexdigest(), "report_bytes": len(report_bytes),
        "holdout_scored": False, "selected_candidate": True,
        "completed_search_fits": 1, "completed_search_folds": 2,
    }
    # A report file which is not the exact anchored receipt cannot prove fitting.
    (design / relative / "report.json").write_text('{"tampered":true}', encoding="utf-8")
    ambiguous = worker._search_evidence(tmp_path, stages)
    assert ambiguous["completed_search_fits"] is ambiguous["completed_search_folds"] is None
    assert ambiguous["selected_candidate"] is False
    assert ambiguous["last_search_attempt"] == "reserved"


def test_stop_reason_reports_actual_host_cutoff_not_an_inferred_fit_failure():
    assert worker._stop_reason("stopped", host="deadline", pipeline={"stages": {"customer_report": {"status": "failed"}}},
                               search={"last_search_attempt": "reserved"}) == "deadline"
    assert worker._stop_reason("failed", host=None, pipeline={"status": "runtime_exhausted", "stages": {"intake": {}}},
                               search=None) == "unknown"
    assert worker._stop_reason("failed", host=None, pipeline={"stages": {"design_run": {"status": "failed"}}},
                               search={"last_search_attempt": "failed"}) == "search_candidate_failed"


def _fixture_report(project):
    from hashlib import sha256

    folder = project / "run" / "08_report"
    folder.mkdir(parents=True)
    body = b'{"recommendation_code":"search_only","holdout_scored":false}\r\n'
    md = "# 합성 앱 보고서\r\n\r\n".encode("utf-8")
    (folder / "customer_report.json").write_bytes(body)
    (folder / "customer_report.md").write_bytes(md)
    evidence = {"holdout_scored": False, "report_bytes": len(body), "report_sha256": sha256(body).hexdigest()}
    return folder, body, md, evidence


def test_hosted_report_archive_keeps_exact_app_bytes_and_bound_digest(tmp_path, monkeypatch):
    import base64
    import json
    from hashlib import sha256

    folder, body, md, evidence = _fixture_report(tmp_path)
    # The app's other emitted assets must never be included in this delivery.
    (folder / "customer_report.html").write_bytes(b"<html>not transported</html>")
    monkeypatch.setenv("AUTOML_HOSTED_REPORT_DELIVERY", "1")
    raw = worker._report_archive(tmp_path, status="reported", report_created=True, evidence=evidence)
    archive = json.loads(raw)
    assert set(archive) == {"version", "files"}
    assert archive["version"] == "hosted-studio-report.v1"
    assert set(archive["files"]) == {"customer_report.json", "customer_report.md"}
    for name, exact in (("customer_report.json", body), ("customer_report.md", md)):
        file = archive["files"][name]
        assert set(file) == {"sha256", "bytes", "base64"}
        assert file["bytes"] == len(exact)
        assert file["sha256"] == sha256(exact).hexdigest()
        assert base64.b64decode(file["base64"], validate=True) == exact


@pytest.mark.parametrize("enabled,status,created", [(None, "reported", True), ("0", "reported", True),
                                                    ("true", "reported", True), ("1", "stopped", True),
                                                    ("1", "reported", False)])
def test_hosted_report_archive_does_not_read_if_not_enabled_and_reported(tmp_path, monkeypatch, enabled, status, created):
    from harness import _artifact_io

    _, _, _, evidence = _fixture_report(tmp_path)
    if enabled is None:
        monkeypatch.delenv("AUTOML_HOSTED_REPORT_DELIVERY", raising=False)
    else:
        monkeypatch.setenv("AUTOML_HOSTED_REPORT_DELIVERY", enabled)

    def unexpected_read(*_args, **_kwargs):
        raise AssertionError("Report files must remain untouched.")

    monkeypatch.setattr(_artifact_io, "read_artifact_bytes", unexpected_read)
    assert worker._report_archive(tmp_path, status=status, report_created=created, evidence=evidence) is None


@pytest.mark.parametrize("damage", ("json_digest", "json_over_cap", "md_over_cap", "md_missing",
                                    "md_non_utf8", "non_development_evidence", "bool_size"))
def test_hosted_report_archive_omits_partial_corrupted_or_unbound_pair(tmp_path, monkeypatch, damage):
    folder, body, _, evidence = _fixture_report(tmp_path)
    monkeypatch.setenv("AUTOML_HOSTED_REPORT_DELIVERY", "1")
    if damage == "json_digest":
        (folder / "customer_report.json").write_bytes(body.replace(b"false", b"true "))
    elif damage == "json_over_cap":
        evidence["report_bytes"] = worker._REPORT_DELIVERY_LIMIT + 1
    elif damage == "md_over_cap":
        (folder / "customer_report.md").write_bytes(b"A" * (worker._REPORT_DELIVERY_LIMIT + 1))
    elif damage == "md_missing":
        (folder / "customer_report.md").unlink()
    elif damage == "md_non_utf8":
        (folder / "customer_report.md").write_bytes(b"\xff")
    elif damage == "non_development_evidence":
        evidence["holdout_scored"] = True
    else:
        evidence["report_bytes"] = True
    assert worker._report_archive(tmp_path, status="reported", report_created=True, evidence=evidence) is None


def test_hosted_report_archive_rejects_indirect_report_directory(tmp_path, monkeypatch):
    import os

    if os.name != "posix":
        pytest.skip("Synthetic link setup uses POSIX symlink fixture.")
    folder, _, _, evidence = _fixture_report(tmp_path)
    original = folder.with_name("not-the-app-report")
    folder.rename(original)
    folder.symlink_to(original, target_is_directory=True)
    monkeypatch.setenv("AUTOML_HOSTED_REPORT_DELIVERY", "1")
    assert worker._report_archive(tmp_path, status="reported", report_created=True, evidence=evidence) is None


def test_app_preconsultation_failure_keeps_split_phase_after_interruption_report(tmp_path):
    """Run the real reserve stage and recovery receipt, never a model or consult."""
    from harness._artifact_io import json_bytes, read_json
    from harness.pipeline import run_pipeline
    from harness.studio_worker import _report_interruption

    source = tmp_path / "development.csv"
    source.write_bytes(b"feature,target\n1,2\n")
    output = tmp_path / "run"
    state = {"status": "failed", "tokens": 0, "error": "Synthetic intake test"}
    (tmp_path / "state.json").write_bytes(json_bytes(state))

    def no_consult(*_a, **_kw):
        pytest.fail("Stock pipeline must stop before consultation")

    with pytest.raises(ValueError, match="at least two distinct split units") as failure:
        run_pipeline(data=source, output_dir=output, service_client=object(), customer_client=no_consult,
                     root=tmp_path, evaluate_holdout=False, no_public_data=True, llm_owned_research=True)
    assert worker._verdict(tmp_path) == ("failed", False, "split")
    _report_interruption(tmp_path, state, failure.value)

    summary = read_json(output / "pipeline_summary.json")
    assert summary["stages"]["reserve_data"]["status"] == "failed"
    assert summary["stages"]["customer_report"]["status"] == "completed"
    assert summary["holdout"]["status"] == "skipped"
    assert worker._verdict(tmp_path) == ("failed", False, "split")
    assert worker._stop_reason("failed", host=None, pipeline=summary, search=None) != "report_failed"


def test_a_secondary_failed_interruption_report_does_not_mask_first_failure(tmp_path):
    from harness._artifact_io import json_bytes

    output = tmp_path / "run"
    output.mkdir()
    pipeline = {"status": "failed", "stages": {"intake": {"status": "failed"}, "customer_report": {"status": "failed"}}}
    (output / "pipeline_summary.json").write_bytes(json_bytes(pipeline))
    assert worker._verdict(tmp_path) == ("failed", False, "consultation")
    assert worker._stop_reason("failed", host=None, pipeline=pipeline, search=None) != "report_failed"

    pipeline["stages"]["intake"]["status"] = "completed"
    (output / "pipeline_summary.json").write_bytes(json_bytes(pipeline))
    assert worker._verdict(tmp_path) == ("failed", False, "report")
    assert worker._stop_reason("failed", host=None, pipeline=pipeline, search=None) == "report_failed"


@pytest.mark.parametrize("invalid", [None, "reason", "outcome", "stage", "holdout", "search_record"])
def test_static_active_date_limit_is_not_a_completed_research_report(tmp_path, invalid):
    from harness._artifact_io import json_bytes

    run = tmp_path / "run"
    report = run / "08_report"
    report.mkdir(parents=True)
    phase = "evaluation_criteria_unresolved"
    (tmp_path / "state.json").write_bytes(json_bytes({"status": "completed"}))
    stages = {
        "design_splits": {"status": "completed", "outcome": phase, "reason_code": "static_active_date_inputs"},
        "customer_report": {"status": "completed"},
    }
    pipeline = {"status": phase, "stages": stages, "holdout": {"status": "skipped", "reason": phase}}
    for suffix in ("json", "md", "html"):
        (report / ("customer_report." + suffix)).write_bytes(json_bytes(
            {"recommendation_code": phase, "holdout_scored": False}))
    if invalid == "reason":
        stages["design_splits"]["reason_code"] = "/private/unknown"
    elif invalid == "outcome":
        stages["design_splits"]["outcome"] = "unknown"
    elif invalid == "stage":
        stages["design_splits"]["status"] = "running"
    elif invalid == "holdout":
        pipeline["holdout"]["reason"] = "disabled"
    elif invalid == "search_record":
        stages["design_run"] = {"status": "running"}
    (run / "pipeline_summary.json").write_bytes(json_bytes(pipeline))

    status, created, observed_phase = worker._verdict(tmp_path)
    assert created is False
    reason = worker._stop_reason(status, host=None, pipeline=pipeline, search=None)
    if invalid is None:
        assert (status, observed_phase, reason) == ("stopped", "split", "static_active_date_inputs")
        assert worker._search_evidence(tmp_path, pipeline) is None
        assert worker._report_archive(tmp_path, status=status, report_created=created, evidence=None) is None
        assert worker._stop_reason(status, host="deadline", pipeline=pipeline, search=None) == "deadline"
    else:
        assert reason != "static_active_date_inputs"


def test_hosted_accelerometer_study_is_explicit_and_does_not_change_defaults():
    import hosted_dot_accelerometer_source as accel
    import yaml

    assert worker._approved_study(worker._UCI) == (origin.approve_source, worker._verify_application_input, worker._GOAL)
    assert worker._approved_study(worker._EIA)[1:] == (worker._verify_eia_input, worker._EIA_GOAL)
    assert worker._approved_study(worker._ACCEL) == (accel.approve_source, worker._verify_accelerometer_input,
                                                    worker._ACCEL_GOAL)
    for unknown in ("", accel.CSV_NAME, "https://example.invalid/", "uci-accelerometer"):
        with pytest.raises(ValueError, match="No approved hosted study"):
            worker._approved_study(unknown)
    workflow = yaml.load((SCRIPTS.parent / ".github/workflows/hosted-dot-studio.yml").read_text(encoding="utf-8"),
                         Loader=yaml.BaseLoader)
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["on"]["push"] == {"branches": ["ci/automl-hosted-dot-studio"],
                                     "paths": [".github/dot-relay-studio.public.json"]}
    action = yaml.load((SCRIPTS.parent / ".github/actions/hosted-dot-studio/action.yml").read_text(encoding="utf-8"),
                       Loader=yaml.BaseLoader)
    assert action["inputs"]["study"]["default"] == worker._UCI


def _accelerometer_meta():
    import hosted_dot_accelerometer_source as accel

    return {
        "message": worker._ACCEL_GOAL, "filename": accel.CSV_NAME, "config": {},
        "provider": "dot_assisted", "model": "gpt-6.2-astra", "effort": "ultra",
        "search_only": True, "public_research": False, "max_tokens": None,
        "profile": {"filename": accel.CSV_NAME, "rows": accel.ROWS, "columns": list(accel.HEADER), "warnings": []},
    }


def test_hosted_accelerometer_pre_role_checks_actual_intake_validator(tmp_path, monkeypatch):
    from harness._artifact_io import json_bytes
    import hosted_dot_accelerometer_source as accel

    monkeypatch.setattr(accel, "file_digest", lambda path, *, exact_size:
                        accel.APP_SHA256 if path == tmp_path / "input.csv" and exact_size == accel.APP_BYTES else None)
    meta_path = tmp_path / "meta.json"
    base = _accelerometer_meta()

    def verify(update):
        meta_path.write_bytes(json_bytes(update))
        worker._verify_accelerometer_input(tmp_path)

    verify(base)
    for field, value in (("message", "different scope"), ("filename", "other.csv"), ("provider", "openai"),
                         ("public_research", True), ("search_only", False), ("max_tokens", 5),
                         ("model", "another-model"), ("effort", "max"), ("config", {"target_col": "x"})):
        with pytest.raises(ValueError, match="development scope"):
            verify({**base, field: value})
    for field, value in (("filename", "guest.csv"), ("rows", 10), ("columns", ["different"]),
                         ("warnings", ["unexpected"]), ("storage", "parquet")):
        with pytest.raises(ValueError, match="ordinary CSV projection"):
            verify({**base, "profile": {**base["profile"], field: value}})
    monkeypatch.setattr(accel, "file_digest", lambda *_a, **_kw: "0" * 64)
    with pytest.raises(ValueError, match="ordinary CSV projection"):
        verify(base)


def test_hosted_accelerometer_worker_cli_blocks_nonapproved_source_before_app(tmp_path, monkeypatch):
    from io import BytesIO
    import json
    from types import SimpleNamespace
    import hosted_dot_accelerometer_source as accel

    source = tmp_path / accel.CSV_NAME
    source.write_bytes(b"not the approved publisher bytes")
    output = BytesIO()
    monkeypatch.setattr(sys, "argv", ["worker", "--study", worker._ACCEL, "--source", str(source),
                                       "--work-dir", str(tmp_path / "not-created")])
    monkeypatch.setattr(worker, "sys", SimpleNamespace(stdin=SimpleNamespace(buffer=BytesIO()),
                                                        stdout=SimpleNamespace(buffer=output)))
    monkeypatch.setattr(worker, "_runtime_limits", lambda: (1, 2, 3, 0))
    monkeypatch.setattr(worker, "_run", lambda *_a, **_kw: pytest.fail("unverified source reached app"))
    assert worker.main() == 0
    terminal = json.loads(output.getvalue())
    assert terminal["phase"] == "startup" and terminal["stopReason"] == "startup_failed"
    assert terminal["calls"] == 0 and terminal["reportCreated"] is False
