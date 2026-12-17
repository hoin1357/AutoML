from types import SimpleNamespace

import pytest

from harness import studio_grouped_preview as preview, studio_worker
from harness._artifact_io import read_json
from harness.model_lab.orchestration.journal import atomic_json
from harness.studio import _consultation_checkpoint
from harness.studio_composite_contract import composite_offer


pytestmark = pytest.mark.local_contract


def setup_case(tmp_path, monkeypatch):
    project = tmp_path / ("b" * 32)
    project.mkdir()
    path = project / "input.csv"
    path.write_bytes(b"blend,site,outcome\nA,x,1\nA,x,0\nB,x,1\nB,y,2\n")
    profile = dict(id=project.name, filename="train.csv", columns=["blend", "site", "outcome"],
                   dates=[], ids=[], rows=4)
    review = dict(strategy="single", indices=[0], options=dict(mode="composite"),
                  composite=dict(group_fields=["blend", "site"], target="outcome", excluded_fields=[],
                                 unseen_unit="unseen registered blend and site combinations"))
    session = SimpleNamespace(project=project, meta=dict(id=project.name, config={}, profile=profile),
                              state=dict(messages=[], turn=0), remaining=lambda: None)
    def reply():
        text = composite_offer(review, profile)["accept_text"]
        record = dict(text=text)
        atomic_json(project / "reply-1.json", record)
        return record
    session.wait_for_reply = reply
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(tmp_path / "ledger"))
    return session, profile, review


def test_preview_bound_without_split_training_or_scoring(tmp_path, monkeypatch):
    s, profile, review = setup_case(tmp_path, monkeypatch)
    preview.ask_for_approval(s, review, profile)
    preview.complete_preview(s, [])
    summary = read_json(s.project / "run/pipeline_summary.json")
    assert summary["grouped_preview"] == dict(row_count=4, unit_count=3, repeated_row_count=1)
    assert summary["holdout"] == dict(status="skipped", reason=preview.REASON)
    assert summary["status"] == "grouped_preview_only" and summary["deployment_recommendation"] is None
    assert set(summary["stages"]) == {"intake"}
    assert not list((s.project / "run").glob("0*"))
    assert not (tmp_path / "ledger/holdouts").exists()
    assert not (tmp_path / "ledger/confirmations").exists()
    assert not (tmp_path / "ledger/preregistrations").exists()
    assert _consultation_checkpoint(s.project, {}, {}) is None


@pytest.mark.parametrize("damage", ["schema", "bytes", "confirmation", "target", "stale_config", "missing"])
def test_bound_preview_never_reinterprets_changed_inputs(tmp_path, monkeypatch, damage):
    s, profile, review = setup_case(tmp_path, monkeypatch)
    preview.ask_for_approval(s, review, profile)
    if damage == "schema":
        profile["rows"] += 1
    elif damage == "bytes":
        path = s.project / "input.csv"
        path.write_bytes(path.read_bytes().replace(b"A,x,1", b"C,x,1"))
    elif damage == "confirmation":
        atomic_json(s.project / "reply-1.json", {"text": "yes"})
    elif damage == "target":
        path = s.project / preview.BOUND
        bound = read_json(path)
        bound["terms"]["target"] = "blend"
        atomic_json(path, bound)
    elif damage == "stale_config":
        s.meta["config"] = dict(split_mode="kfold")
    else:
        (s.project / preview.BOUND).unlink()
    with pytest.raises((ValueError, OSError)):
        preview.complete_preview(s, [])
    assert not (s.project / "run").exists()
    assert not (tmp_path / "ledger").exists()


def test_stale_intent_refuses_restart_before_transport_or_pipeline(tmp_path, monkeypatch):
    s, profile, review = setup_case(tmp_path, monkeypatch)
    preview.ask_for_approval(s, review, profile)
    atomic_json(s.project / "meta.json", dict(s.meta, message="preview", max_seconds=60, max_tokens=None))
    monkeypatch.setattr(studio_worker, "_transport", lambda _: None)
    def forbidden(*args, **kwargs):
        pytest.fail("Existing composite intent dispatched a second workflow")
    monkeypatch.setattr(studio_worker, "run_pipeline", forbidden)
    monkeypatch.setattr(studio_worker._Session, "select_tables", forbidden)
    assert studio_worker.run(s.project, {}) == 1
    assert not (s.project / "run").exists()
    assert not (tmp_path / "ledger").exists()


def test_overlap_induced_rejection_does_not_switch_to_another_workflow(tmp_path, monkeypatch):
    s, profile, review = setup_case(tmp_path, monkeypatch)
    preview.ask_for_approval(s, review, profile)
    preview.complete_preview(s, [])
    new = tmp_path / ("c" * 32)
    new.mkdir()
    (new / "input.csv").write_bytes((s.project / "input.csv").read_bytes())
    s.project = new
    s.meta.update(id=new.name)
    profile.update(id=new.name)
    def reply():
        record = {"text": composite_offer(review, profile)["accept_text"]}
        atomic_json(new / "reply-1.json", record)
        return record
    s.wait_for_reply = reply
    preview.ask_for_approval(s, review, profile)
    with pytest.raises(ValueError):
        preview.complete_preview(s, [])
    assert not (new / preview.FROZEN).exists()
    assert not (new / "run/05_splits").exists()



def test_source_limits_precede_geometry_and_ledger(tmp_path, monkeypatch):
    from harness import composite_units, grouped_source_ledger

    s, profile, review = setup_case(tmp_path, monkeypatch)
    preview.ask_for_approval(s, review, profile)
    monkeypatch.setattr(grouped_source_ledger, "_MAX_ROWS", 2)
    def forbidden(*args, **kwargs):
        pytest.fail("A rejected source reached geometry or ledger reservation")
    monkeypatch.setattr(composite_units, "preview_group_geometry", forbidden)
    monkeypatch.setattr(grouped_source_ledger, "reserve_grouped_source", forbidden)
    with pytest.raises(ValueError, match="grouped_source_invalid_record_or_limit"):
        preview.complete_preview(s, [])
    assert not (s.project / "run").exists()
    assert not (tmp_path / "ledger").exists()
