import json

import pytest

from harness.model_lab.orchestration.journal import DesignJournal
from harness.reporting.customer_report import _design_state


def test_large_journal_preserves_prior_bytes_and_recovers_latest_snapshot(tmp_path):
    journal = DesignJournal(tmp_path)
    journal.record({"note": "한글" * 180_000 + "\u2028두 번째 줄"}, "start")
    previous = journal.journal_path.read_bytes()
    assert len(previous) > 1024 * 1024
    journal.record({"value": 2}, "end")
    data = journal.journal_path.read_bytes()
    assert data.startswith(previous)
    assert json.loads(data[len(previous):])["sequence"] == 2
    journal.state_path.unlink()
    assert _design_state(tmp_path) == ({"value": 2}, 2)
    assert journal.restore() == {"value": 2}


def test_journal_interrupted_during_staging_preserves_committed_files(tmp_path, monkeypatch):
    journal = DesignJournal(tmp_path)
    journal.record({"value": 1}, "first")
    previous = journal.journal_path.read_bytes()
    mirror = journal.state_path.read_bytes()

    def interrupted(*args):
        yield previous
        raise KeyboardInterrupt

    monkeypatch.setattr(journal, "_journal_chunks", interrupted)
    with pytest.raises(KeyboardInterrupt):
        journal.record({"value": 2}, "next")
    assert journal.journal_path.read_bytes() == previous
    assert journal.state_path.read_bytes() == mirror
    assert not list(tmp_path.glob(".artifact-*"))


@pytest.mark.parametrize("bad", [{"state": {"value": 0}}, {"sequence": 2}, {"sha256": ""}])
def test_restore_and_report_check_earlier_events_before_using_last(tmp_path, bad):
    journal = DesignJournal(tmp_path)
    journal.record({"value": 1}, "first")
    journal.record({"value": 2}, "second")
    first, second = journal.journal_path.read_bytes().splitlines()
    journal.journal_path.write_bytes(json.dumps({**json.loads(first), **bad}).encode() + b"\n" + second + b"\n")
    journal.state_path.write_text("{}")
    with pytest.raises(ValueError, match="integrity"):
        journal.restore()
    with pytest.raises(ValueError, match="integrity"):
        _design_state(tmp_path)
    assert journal.state_path.read_text() == "{}"


def test_legacy_event_only_report_uses_mirror_but_cannot_resume(tmp_path):
    journal = DesignJournal(tmp_path)
    journal.journal_path.write_text('{"event": "first"}\n\n{"event": "second"}\n', encoding="utf-8-sig")
    journal.state_path.write_text('{"turns": 2}')
    assert _design_state(tmp_path) == ({"turns": 2}, 2)
    with pytest.raises(ValueError):
        journal.restore()
