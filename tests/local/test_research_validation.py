"""Regression tests for the external Studio validation runner."""

import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from harness.paths import project_root
from scripts import research_checks as checks, validate_research as driver


pytestmark = pytest.mark.local_contract


def source(path, data=b"x,y\n1,2\n"):
    return driver.Source(path=str(path), sha256=hashlib.sha256(data).hexdigest())


def test_benchmark_targets_do_not_leak_into_current_research_or_ui():
    root = project_root()
    targets = {json.loads(p.read_bytes())["target_col"] for p in (root / "benchmarks/configs").glob("*_config.json")}
    paths = [*(root / "src/harness").rglob("*.py"), *(root / "prompts").glob("*.md"),
             *(root / "web").glob("*.ts*"), root / "web/public/app.js"]
    for path in paths:
        if path.name == "domain_research.py":  # public literature search vocabulary
            continue
        text = path.read_text(encoding="utf-8").casefold()
        for target in targets:
            if len(target) > 1:
                assert target.casefold() not in text, (path, target)


def test_sources_are_pinned_and_reserved_directories_never_read(tmp_path, monkeypatch):
    public = tmp_path / "dev.csv"
    public.write_bytes(b"x,y\n1,2\n")
    assert driver.materialize(source("dev.csv"), tmp_path, tmp_path) == public
    with pytest.raises(ValueError, match="digest"):
        driver.materialize(source("dev.csv", b"old"), tmp_path, tmp_path)
    sealed = tmp_path / "confirmation" / "dev.csv"
    sealed.parent.mkdir()
    sealed.touch()
    with pytest.raises(ValueError, match="Reserved"):
        driver.materialize(source(sealed), tmp_path, tmp_path)
    monkeypatch.setattr(driver, "fetch_pinned_https", lambda url: pytest.fail("Reserved URL fetched"))
    with pytest.raises(ValueError, match="Reserved"):
        driver.materialize(source("https://example.org/holdout/dev.csv"), tmp_path, tmp_path)


def study(**values):
    args = dict(id="a", seconds=60, inputs=[source("dev.csv")], messages=["start", "change"],
                accept="accept", expect={"capacity": 3})
    return driver.Case(**(args | values))


def test_live_requires_explicit_execution_before_starting_studio(tmp_path):
    suite = tmp_path / "cases.json"
    driver.save(suite, dict(cases=[study().model_dump(mode="json")]))
    with pytest.raises(SystemExit) as err:
        driver.main([str(suite), "--output", str(tmp_path / "result")])
    assert err.value.code == 2 and not (tmp_path / "result").exists()
    with pytest.raises(ValueError, match="Unknown expectations"):
        study(expect={"traget": "name"})


def test_customer_revision_precedes_consent_and_is_sent_only_once(monkeypatch):
    states = iter([("waiting", 1), ("waiting", 1), ("waiting", 2), ("completed", 2)])
    posts = []

    class Client:
        def get(self, path):
            status, turn = next(states)
            return SimpleNamespace(raise_for_status=lambda: None,
                                   json=lambda: dict(status=status, turn=turn, offer=True))

        def post(self, path, **kw):
            posts.append((path, kw.get("json")))
            return SimpleNamespace(raise_for_status=lambda: None)

    monkeypatch.setattr(driver.time, "sleep", lambda _: None)
    driver.wait_for_studio(Client(), "job", study())
    assert posts == [("job/reply", dict(text="change", turn=1)), ("job/reply", dict(text="accept", turn=2))]
    states = iter([("completed", 1)])
    with pytest.raises(ValueError, match="last customer revision"):
        driver.wait_for_studio(Client(), "job", study())
    assert len(posts) == 2
    states = iter([("waiting", 1)])
    with pytest.raises(ValueError, match="scripted reply"):
        driver.wait_for_studio(Client(), "job", study(messages=["start"], accept=None))
    assert posts[-1][0] == "job/cancel"


def test_equivalent_rewordings_require_the_same_final_scope():
    cases = [study(id=str(i), equivalent="same") for i in range(2)]
    rows = [dict(capacity=3, errors=[], model_score=score) for score in (0.82, 0.83)]
    checks.compare_equivalent(cases, rows)
    assert not any(row["errors"] for row in rows)
    rows[-1]["capacity"] = 5
    checks.compare_equivalent(cases, rows)
    assert all("capacity" in row["errors"][0] for row in rows)


def test_reviewed_phrasings_do_not_mask_a_changed_time_window():
    options = ["접수한 시점", "기록을 받은 때"]
    cases = [study(id=str(i), equivalent="same", expect=dict(decision_time=options)) for i in range(2)]
    rows = [dict(decision_time=text, errors=[], target_maturity_days=1) for text in options]
    for case, row in zip(cases, rows, strict=True):
        checks.check_expected(case.expect, row)
    checks.compare_equivalent(cases, rows)
    assert not any(row["errors"] for row in rows)
    rows[-1]["target_maturity_days"] = 7
    checks.compare_equivalent(cases, rows)
    assert all("target_maturity_days" in row["errors"][0] for row in rows)
    with pytest.raises(ValueError, match="decision_time"):
        checks.check_expected(cases[0].expect, dict(decision_time="마감 때"))


def test_usage_gap_is_retained_alongside_stage_diagnostics(tmp_path):
    run = tmp_path / "run"
    attempts = run / "02_consultation/service_attempts"
    attempts.mkdir(parents=True)
    driver.save(run / "pipeline_summary.json", dict(stages=dict(intake=dict(status="failed", error_type="BrokerError"))))
    driver.save(attempts / "a.result.json", dict(validation_error=dict(code="invalid", detail_code="scope_changed")))
    row = dict(call=1, schema="step", stage="intake", input_tokens=110, output_tokens=None, transport_status="timeout")
    (run / "llm_attempts.jsonl").write_text(json.dumps(row) + "\n", encoding="utf8")
    item = dict(calls=1, tokens=110, unknown_usage=1, errors=[])
    checks._check_usage(run, {}, item)
    checks.record_failure(run, item)
    assert item["errors"] and item["unmetered_calls"][0]["transport_status"] == "timeout"
    assert item["failed_stages"] == {"intake": "BrokerError"}
    assert item["consultation_errors"] == ["scope_changed"]


def test_invalid_results_and_unapproved_prediction_use_are_rejected(tmp_path):
    item = dict(trials=2, features=["a", "b"], task="regression", status="pending_operations", receipt_sha256="x")
    checks.check_expected(dict(min_trials=2, features=["b", "a"]), item)
    for invalid in (dict(exclude=["a"]), dict(min_trials=3), dict(target="missing")):
        with pytest.raises(ValueError):
            checks.check_expected(invalid, item)
    p = tmp_path / "predictions.csv"
    for value in ("nan,참고용", "1,운영", ",참고용"):
        p.write_text(f"row_number,prediction,prediction_use\n1,{value}\n", encoding="utf8")
        with pytest.raises(ValueError):
            checks._prediction(p, source(p, p.read_bytes()), item)


def test_a_failed_receipt_does_not_skip_later_cases_or_rerun_a_model(tmp_path, monkeypatch):
    suite = tmp_path / "cases.json"
    driver.save(suite, dict(cases=[dict(id=i, run=i, expect=dict(target="a")) for i in ("bad", "good")]))
    monkeypatch.setattr(driver, "run_studio", lambda *args: pytest.fail("Replaying should never retrain"))
    monkeypatch.setattr(checks, "check_study", lambda run, case, item, base:
                        checks.require(run.name == "good", "Report mismatch."))
    output = tmp_path / "results"
    assert driver.main([str(suite), "--output", str(output)]) == 1
    report = json.loads((output / "results.json").read_bytes())
    assert report["failed"] == ["bad"] and report["passed"] == 1
    retry, = json.loads((output / "retry.json").read_bytes())["cases"]
    assert retry["run"] == str(tmp_path / "bad")


def test_qa_studio_development_cv_genuine_windows_guard(capsys, tmp_path):
    if (os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("GITHUB_WORKFLOW") != "Windows contracts"
            or os.environ.get("GITHUB_JOB") != "contracts"
            or os.environ.get("GITHUB_EVENT_NAME") != "push"
            or os.environ.get("GITHUB_REF") != "refs/heads/qa/studio-development-cv-guarded-proof"):
        pytest.skip("dedicated Studio guarded development CV proof branch only")

    from harness.model_lab.runtime import select_backend

    assert os.environ.get("HARNESS_KITCHEN_BACKEND") == "windows_guarded"
    assert select_backend() == "windows_guarded"

    from harness import studio_worker
    from harness.model_lab.development_cv import DevelopmentEvidence
    from test_studio_synthetic_development_cv import _settings, _setup

    project, job, host = _setup(tmp_path, timeout_seconds=25)
    # No worker or runtime patch: this is Studio dispatch into the native Job Object guard.
    evidence = studio_worker.run(project, _settings(), _synthetic_development_cv=job)
    assert type(evidence) is DevelopmentEvidence
    assert host.spent and evidence.proposal_sha256 == job.accepted_plan_sha256
    assert [(r.candidate_sha256, r.fold_id, r.train_rows, r.validation_rows, r.metric_id)
            for r in evidence.observations] == [
        (candidate, fold.fold_id, 3, 3, "mae")
        for candidate in job.plan.candidate_sha256s for fold in job.plan.folds]
    assert [r.value for r in evidence.observations] == pytest.approx([3, 3, 6, 6], rel=0, abs=1.e-12)
    assert {path.name for path in project.iterdir()} == {"meta.json", "worker.json"}
    with capsys.disabled():
        print("\nAUTOML_QA_STUDIO_DEV_CV_GUARDED_PASS candidates=2 folds=2 scores=4 metric=mae", flush=True)


def test_qa_studio_development_cv_deterministic_join_windows(capsys, tmp_path):
    if (os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("GITHUB_WORKFLOW") != "Windows contracts"
            or os.environ.get("GITHUB_JOB") != "contracts"
            or os.environ.get("GITHUB_EVENT_NAME") != "push"
            or os.environ.get("GITHUB_REF") != "refs/heads/qa/studio-development-cv-deterministic-join"):
        pytest.skip("dedicated Studio deterministic QA join proof branch only")

    from test_studio_development_cv_join import genuine_windows_join
    genuine_windows_join(tmp_path)
    with capsys.disabled():
        print("\nAUTOML_QA_STUDIO_CV_JOIN_PASS mode=scripted approval=qa_policy human=0 actual_llm=0 "
              "features=2 candidates=2 folds=2 scores=4 metric=mae official=0", flush=True)


def test_qa_studio_autonomous_intake_calendar_windows(capsys, tmp_path):
    """Exercise the native entry points, not a mocked Windows identity."""
    if (os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("GITHUB_WORKFLOW") != "Windows contracts"
            or os.environ.get("GITHUB_JOB") != "contracts"
            or os.environ.get("GITHUB_EVENT_NAME") != "push"
            or os.environ.get("GITHUB_REF") != "refs/heads/qa/studio-autonomous-intake-calendar"):
        pytest.skip("dedicated synthetic intake/calendar proof branch only")

    from collections import Counter
    from subprocess import DEVNULL, run
    import sys
    from xml.etree import ElementTree
    from harness.model_lab.runtime import select_backend

    assert os.name == "nt" and os.environ.get("RUNNER_OS") == "Windows"
    assert select_backend() == "windows_guarded"
    expected = {
        "test_studio_autonomous_intake_entry": 7,
        "test_studio_observed_calculation_entry": 14,
        "test_studio_observed_calendar_catalog": 3,
        "test_observed_local_slots": 15,
    }
    # Keep credentials and parent pytest hooks out of the nested, fixed-fixture run.
    platform_vars = {"SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "PATHEXT", "USERPROFILE",
                     "LOCALAPPDATA", "TEMP", "TMP", "TZDIR", "PROGRAMDATA",
                     "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS"}
    env = {key: value for key, value in os.environ.items() if key.upper() in platform_vars}
    env.update(HARNESS_KITCHEN_BACKEND="windows_guarded", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    receipt = tmp_path / "synthetic-suite.xml"
    cases = [f"tests/local/{module}.py" for module in expected]
    result = run([sys.executable, "-X", "utf8", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q",
                  f"--junitxml={receipt}", *cases], cwd=project_root(), env=env,
                 stdout=DEVNULL, stderr=DEVNULL, timeout=360, check=False)
    # Never emit the child's artifact bytes or output. Count exact completed cases only.
    assert receipt.is_file(), f"Synthetic intake/calendar suite did not generate a test receipt (exit={result.returncode})"
    records = ElementTree.parse(receipt).findall(".//testcase")
    counts = Counter(case.attrib["classname"].rsplit(".", 1)[-1] for case in records)
    states = Counter(child.tag for case in records for child in case
                     if child.tag in {"failure", "error", "skipped"})
    assert counts == expected and not states and result.returncode == 0, (dict(counts), dict(states), result.returncode)
    with capsys.disabled():
        print("\nAUTOML_QA_STUDIO_AUTONOMOUS_INTAKE_CALENDAR_PASS mode=scripted synthetic=1 cases=39 "
              "metadata_only=1 calendar_plan_or_hold=1 calendar_execution_in_roles=0 "
              "kernel_fixture_tests=15 human=0 actual_llm=0 fits=0 official=0", flush=True)
