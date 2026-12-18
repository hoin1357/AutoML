"""Routine denial checks against actual registered legacy Studio URL shapes, not imagined pilot routes."""
from hashlib import sha256

from test_studio_observed_pilot import RoleFixture
from test_studio_observed_pilot_app import serve
from test_studio_observed_pilot_crosscheck import proposed


def _snapshot(folder):
    return {p.relative_to(folder).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def test_real_legacy_actions_are_absent_and_do_not_mutate_project(tmp_path, monkeypatch):
    workspace = (tmp_path / "pilot").resolve()
    ledger = tmp_path / "isolated-official-ledger"
    ledger.mkdir()
    monkeypatch.setenv("HARNESS_REFEREE_LEDGER", str(ledger))
    roles = RoleFixture()
    with serve(workspace, roles) as (browser, nonce):
        ident, _ = proposed(browser, nonce)
        legacy = "/api/projects/" + ident
        before = _snapshot(workspace)
        for suffix in ("/predict", "/predict-current", "/review-prediction", "/desktop-predict",
                       "/resume", "/retry", "/reply", "/pdf"):
            assert browser.post(legacy + suffix, json={}).status_code == 404
        for suffix in ("", "/events", "/files/report", "/files/observed-report", "/files/template"):
            assert browser.get(legacy + suffix).status_code == 404
        assert browser.post("/api/upload", files={"file": ("fixture.csv", b"example\n1\n", "text/csv")}).status_code == 404
        assert _snapshot(workspace) == before
        assert _snapshot(ledger) == {}
        assert roles.calls == ["observed_grouped_selection"]
