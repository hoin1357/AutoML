"""Real synthetic Studio download; the finished view must never re-enter reads."""
import json

from harness import studio_observed_synthetic_source as source
from harness._artifact_io import json_bytes, sha256
from harness.studio_observed_pilot_app import PilotStart
from test_studio_observed_pilot import RoleFixture
from test_studio_observed_pilot_app import BASE, serve, unlock


def test_download_uses_exact_report_receipt_and_only_source_metadata(tmp_path, monkeypatch):
    workspace = (tmp_path / "isolated-observed-download").resolve()
    roles = RoleFixture(disposition="report")
    with serve(workspace, roles) as (http, nonce):
        unlock(http, nonce)
        # Keep this read-only test compatible with the isolated start-contract update.
        if "action" in PilotStart.model_fields:
            authorization = {"action": "generate_grouped_synthetic_description_only"}
        else:
            assert "generate_synthetic_only" in PilotStart.model_fields
            authorization = {"generate_synthetic_only": True}
        started = http.post(BASE, json={"goal": "Describe only the generated observations.", **authorization})
        started.raise_for_status()
        project = started.json()["project_id"]
        offer = started.json()["offer"]
        route = f"{BASE}/{project}"
        complete = http.post(route + "/decision", json={
            **{key: offer[key] for key in ("turn", "offer_sha256", "token")}, "choice": "accept",
        })
        complete.raise_for_status()
        receipt = complete.json()
        assert receipt["status"] == "reported" and "reportCreated" not in receipt
        directory = workspace / "observed-pilot-projects" / project
        raw = (directory / "run" / "observed-report.v1.json").read_bytes()
        artifact = json.loads(raw)
        assert receipt["report_sha256"] == sha256(raw)
        assert artifact["cohort"] == "isolated_synthetic"
        assert artifact["text"].startswith("합성 시험 데이터(실데이터 아님)\n\n")
        assert artifact["model_created"] is artifact["official_evaluation"] is artifact["prediction"] is False

        def no_source(*args, **kwargs):
            raise AssertionError("A completed report must not reopen the source.")

        monkeypatch.setattr(source.SyntheticObservedStore, "open", no_source)
        monkeypatch.setattr(source._BoundSource, "private_view", no_source)
        monkeypatch.setattr(source, "_original_view", no_source)

        url = route + "/files/observed-report"
        ok = http.get(url)
        assert ok.status_code == 200 and ok.content == artifact["text"].encode("utf-8")
        assert http.get(route + "/files/report").status_code == 404

        state_file = directory / "pilot-state.json"
        state_raw = state_file.read_bytes()
        state = json.loads(state_raw)
        for broken in (
            {**state, "report_sha256": "f" * 64},
            {key: val for key, val in state.items() if key != "report_sha256"},
            {**state, "status": "reviewing"},
            {**state, "generation": "f" * 32},
            [],
        ):
            state_file.write_bytes(json_bytes(broken))
            denied = http.get(url)
            assert denied.status_code == 404 and b"4.5" not in denied.content
        state_file.write_bytes(state_raw)
        selected_file = directory / "observed-report-selection.json"
        selected = selected_file.read_bytes()
        selected_file.write_bytes(json_bytes([]))
        assert http.get(url).status_code == 404
        selected_file.write_bytes(selected)
        assert http.get(url).content == ok.content

        revoked = workspace / ".observed-synthetic-originals-v1" / f"source-{project}.json"
        revoked.rename(revoked.with_suffix(".revoked"))
        assert http.get(url).status_code == 404
        assert not any(workspace.rglob("*.csv"))
        assert roles.calls == ["observed_grouped_selection", "observed_grouped_disposition", "observed_pilot_narrative"]
