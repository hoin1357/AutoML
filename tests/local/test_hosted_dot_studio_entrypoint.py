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


def test_report_evidence_counts_only_completed_real_search_receipts(tmp_path):
    from hashlib import sha256
    import json

    run = tmp_path / "run"
    report = run / "08_report"
    design = run / "07_design_run"
    report.mkdir(parents=True)
    design.mkdir()
    public_report = b'{"something":"actual development report fixture"}'
    (report / "customer_report.json").write_bytes(public_report)
    selected = "candidate-" + "1" * 24
    bundle = design / "bundles" / selected
    bundle.mkdir(parents=True)
    program = b"# never executed\n"
    (bundle / "candidate_pipeline.py").write_bytes(program)
    (bundle / "bundle_manifest.json").write_text(json.dumps({"bundle_id": selected, "source_sha256": sha256(program).hexdigest()}),
                                                encoding="utf-8")
    journal = {
        "selected_bundle_id": selected,
        "candidates": [
            {"bundle_id": selected, "evaluation_status": "completed",
             "search": {"stage": "search", "primary_metric": "accuracy", "folds": [
                 {"fold_id": "f1", "metrics": {"accuracy": .9}},
                 {"fold_id": "f2", "metrics": {"accuracy": .8}},
             ]}},
            {"bundle_id": "proposal", "evaluation_status": "reserved"},
        ],
        "screened_candidates": [{"bundle_id": "screen", "evaluation_status": "completed"}],
    }
    state_file = design / "orchestration_state.json"
    state_file.write_text(json.dumps(journal), encoding="utf-8")
    stages = {"stages": {"design_run": {"selected_bundle_id": selected}}}
    assert worker._report_evidence(tmp_path, stages) == {
        "report_sha256": sha256(public_report).hexdigest(), "report_bytes": len(public_report),
        "holdout_scored": False, "selected_candidate": True,
        "completed_search_fits": 1, "completed_search_folds": 2,
    }
    journal["candidates"][0]["search"]["folds"][1]["fold_id"] = "f1"
    state_file.write_text(json.dumps(journal), encoding="utf-8")
    ambiguous = worker._report_evidence(tmp_path, stages)
    assert ambiguous["completed_search_fits"] is ambiguous["completed_search_folds"] is None
    assert ambiguous["selected_candidate"] is False
