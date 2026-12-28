"""Search-only publication: invented data, scripted mailbox, no evaluator calls."""
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
from pathlib import Path
import sqlite3
from time import monotonic, sleep

import pytest

from harness._artifact_io import json_bytes, write_atomic_bytes, sha256
from harness.assessment_host import AssessmentHostRegistry
from harness.assessment_worker import run_assessment_intake_and_search
from harness.model_lab.app_evaluator_process import AppEvaluatorWorkerClient
from harness.model_lab.declarative_app_assessment import run_app_owned_assessment
from harness.studio_development_publication import DevelopmentPublication, _render
from test_assessment_worker import _launch, _offer, _ontology, _pad, ROOT
from test_studio_full_assessment_e2e import _script


def _study(tmp_path, monkeypatch, action, retry):
    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    original, claim, session, mailbox, raw = _launch(host)
    # Real hosting keeps the research tree separate from the private stores.
    projects = tmp_path / "projects"
    projects.mkdir()
    project = projects / original.name
    project.mkdir(mode=0o700)
    (project / "input.csv").write_bytes(raw)
    (project / "meta.json").write_bytes(json_bytes(json.loads((original / "meta.json").read_bytes()) |
           {"provider": "dot-assessment-research-mailbox"}))
    with sqlite3.connect(host / "host.sqlite") as db:
        store = db.execute("select id from identity").fetchone()[0]
    registry = AssessmentHostRegistry(host / "host.sqlite", store, intake_ledger=claim.intake_ledger,
        confirmation_ledger=claim.confirmation_ledger, final_ledger=claim.custody.ledger)
    public = DevelopmentPublication(registry, projects)
    out = project / "run" / "08_assessment"
    def blocked(*args, **kwargs):
        pytest.fail("DEV stop must not fit a frozen model or request protected access")
    from harness.model_lab import declarative_app_assessment as continuation
    monkeypatch.setattr(continuation, "fit_frozen", blocked)
    monkeypatch.setattr(AppEvaluatorWorkerClient, "confirm", blocked)
    monkeypatch.setattr(AppEvaluatorWorkerClient, "final", blocked)
    def run():
        search = run_assessment_intake_and_search(project, claim, session, root=ROOT)
        assert search.ready_for_freeze_choice(), search.status
        # Stub has no actual pipe or source; a DEV stop must not even call it.
        return run_app_owned_assessment(search, claim, session, AppEvaluatorWorkerClient(None, None), output_dir=out)
    seen, roles = set(), []
    assert public.details(project.name) is None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run)
        deadline = monotonic() + 40
        while not future.done() and monotonic() < deadline:
            for path in mailbox.glob("*/request.json"):
                if path in seen:
                    continue
                seen.add(path)
                req = json.loads(path.read_bytes())
                name = req["schema_name"]
                schema = json.loads(req["schema_json"])
                if name == "DeclarativeFreezeChoice":
                    payload = json.loads(req["messages"][1][1])
                    baseline = payload["measured_comparison"][0]["experiment_id"]
                    assert ("previous_validation_error" in payload) == ("DeclarativeFreezeChoice" in roles)
                    answer = {"action": action, "candidate_id": (payload["models"][0]["experiment_id"]
                              if retry and name not in roles else None), "baseline_id": baseline,
                              "reason": "Raw private text not for publication: hidden-rationale-ABC."}
                elif name in ("ConsultationStep", "OntologyProposal"):
                    answer = _pad(_offer() if name == "ConsultationStep" else _ontology(), schema)
                else:
                    answer = _script(req, roles)
                roles.append(name)
                write_atomic_bytes(path.parent / "response.json", json_bytes({"request_id": req["request_id"],
                    "request_sha256": req["request_sha256"], "raw_response": json.dumps(answer, ensure_ascii=False)}))
            sleep(.01)
        result = future.result(timeout=1)
    assert roles.count("DeclarativeFreezeChoice") == 1 + int(retry) and "DeclarativeFinalChoice" not in roles
    assert result["development_report_verified"] is True and result["status"] == action
    with claim.custody.ledger._transaction(False) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0
    with claim.confirmation_ledger._transaction(False) as db:
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0
    return public, project, out, claim


@pytest.mark.parametrize("action,retry", [("report", False), ("hold", True), ("separate_study", False)])
def test_stopped_study_publishes_exact_aggregate_only_and_fails_closed(tmp_path, monkeypatch, action, retry):
    public, project, out, claim = _study(tmp_path, monkeypatch, action, retry)
    detail = public.details(project.name)
    assert detail["development_action"] == action and detail["fixture_only"]
    assert not detail["official_evaluation"] and not detail["provider_verified"] and "report" not in detail
    recorded = public.read(project.name)
    assert len(recorded["measured"]) == 3 and len({r["experiment_id"] for r in recorded["measured"]}) == 3
    assert all(r["fold_count"] >= 2 and r["search_rows"] > 0 for r in recorded["measured"])
    assert recorded["cited_baseline_id"] in {r["experiment_id"] for r in recorded["measured"] if r["measurement_kind"] == "baseline"}
    for fmt in detail["development_report_formats"]:
        raw, media, name = public.report(project.name, fmt)
        text = raw.decode()
        assert "합성" in text and "독립 최종평가" in text and "연구 역할의 결정" in text
        assert "hidden-rationale" not in text and str(project) not in text and claim.claim_id not in text
        for r in recorded["measured"]:
            assert str(r["mean_score"]) in text and r["experiment_id"] in text
    for forbidden in ["report", "markdown", "template", "input_template.csv", "prediction", "../"]:
        with pytest.raises(ValueError):
            public.report(project.name, forbidden)
    assert not hasattr(public, "predict") and public.details("b"*32) is None
    # Reopened read-only projection must never recreate an absent commitment.
    fresh = DevelopmentPublication(public.registry, project.parent)
    assert fresh.details(project.name) == detail
    anchor = next(claim.intake_ledger.path.parent.glob("development-publication-*/*.json"))
    paths = [out/"development_receipt.json", out/"freeze_response_json", out/"outcome.json",
             out.parent/"07_design_run"/"orchestration_state.json", out.parent/"05_splits"/"recipe.json",
             project/"meta.json", anchor]
    if retry:
        paths.append(out/"freeze_rejection_01.json")
    for path in paths:
        b = path.read_bytes()
        path.write_bytes(b"{}")
        assert fresh.details(project.name) is None
        with pytest.raises(ValueError):
            fresh.report(project.name, "development_report")
        path.write_bytes(b)
    for name in ("confirmation.json", "prefinal_attempt.json", "partition.json"):
        # Must not open the forbidden artifact (a broken symlink is enough).
        marker = out/name
        marker.symlink_to("absent")
        assert fresh.details(project.name) is None
        marker.unlink()
    assert fresh.details(project.name) == detail
    if action == "report":
        # Rehashing coordinated project edits is insufficient: the separate
        # host commitment, not an internally consistent project, is authority.
        old_receipt = (out / "development_receipt.json").read_bytes()
        forged = json.loads(old_receipt)
        forged["action"] = "hold"
        forged["measured"][0]["mean_score"] = 0.987654321
        original_outcome = (out / "outcome.json").read_bytes()
        changed = json.loads(original_outcome) | {"status": "hold"}
        (out / "outcome.json").write_bytes(json_bytes(changed))
        forged["evidence_sha256"]["outcome"] = sha256(json_bytes(changed))
        (out / "development_receipt.json").write_bytes(json_bytes(forged))
        assert fresh.details(project.name) is None
        (out / "outcome.json").write_bytes(original_outcome)
        (out / "development_receipt.json").write_bytes(old_receipt)
        assert fresh.details(project.name) == detail
        # A different *consumed* project is also not a route to this receipt,
        # even if it obtains a copy of every worker artifact and a state flag.
        from test_assessment_host import _source
        other = "b" * 32
        h = fresh.registry
        source, custody = _source(claim.intake_ledger, claim.custody.ledger, "other-stop")
        dev = b"x,outcome\n1,6\n3,5\n"
        registration = {"receipt": source, "custody": custody, "draft_id": other, "project_id": other,
                        "upload_sha256": sha256(dev), "development_sha256": sha256(dev),
                        "approved_scope_sha256": claim.authority.approved_scope_sha256,
                        "model": claim.authority.model, "effort": claim.authority.effort, "max_calls": 15,
                        "max_seconds": 120, "max_response_bytes": 100_000, "final_capable": True}
        handle = h.register(**registration)["handle"]
        h.claim(handle, draft_id=other, project_id=other, upload_bytes=dev,
                approved_scope_sha256=claim.authority.approved_scope_sha256)
        clone = project.parent / other
        shutil.copytree(project, clone)
        (clone / "state.json").write_bytes(json_bytes({"status":"completed", "development_report_verified":True}))
        assert fresh.details(other) is None


def test_render_does_not_interpret_html_or_markdown():
    rec = {"action": "hold", "fixture_only": True, "cited_baseline_id": None, "measured": [
        {"measurement_kind": "model", "search_rows": 10, "experiment_id": "decl-invented", "tool_id": "<b>|[x]",
         "metric_id": "mae", "minimize": True, "fold_count": 2, "mean_score": 1, "worst_score": 2}]}
    html = _render(rec, markdown=False)[0].decode()
    md = _render(rec, markdown=True)[0].decode()
    assert "<b>" not in html and "&lt;b&gt;" in html
    assert "<b>" not in md and r"\|\[x\]" in md


def test_first_anchor_directory_requires_parent_sync_before_commit(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from harness.studio_development_publication import _anchor

    host = tmp_path / "host"
    host.mkdir(mode=0o700)
    ledger = SimpleNamespace(store_id="1" * 32, path=host / "intake")
    project = tmp_path / "projects" / ("2" * 32)
    folder = host / ("development-publication-" + ledger.store_id)
    calls = []

    def fail_sync(fd):
        assert folder.is_dir() and os.path.samestat(os.fstat(fd), host.stat())
        calls.append(1)
        raise OSError("injected parent fsync failure")

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="injected parent fsync failure"):
        _anchor(ledger, project, "3" * 32, create=True)
    # Observation of an existing directory is never a commit or a write.
    assert _anchor(ledger, project, "3" * 32) == (folder, "3" * 32 + ".json")
    assert calls == [1] and not list(folder.iterdir())
