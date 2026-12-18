"""Additional integration checks for the synthetic pilot only. No provider, model, referee, or source upload."""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from harness._artifact_io import sha256
from harness.broker.transport import TransportResult
from test_studio_observed_pilot import RoleFixture
from test_studio_observed_pilot_app import BASE, serve, unlock

REQ = {"goal": "Compare these recorded fixture measurements.", "action": "generate_grouped_synthetic_description_only"}


def proposed(http, nonce):
    unlock(http, nonce)
    grant = http.post(BASE, json=REQ).raise_for_status().json()
    assert grant["status"] == "awaiting_approval"
    offer = grant["offer"]
    return grant["project_id"], {key: offer[key] for key in ("turn", "offer_sha256", "token")}


def test_one_decision_with_two_clients_and_exact_report_bytes(tmp_path):
    workspace = (tmp_path / "pilot").resolve()
    roles = RoleFixture()
    with serve(workspace, roles) as (http, nonce):
        project, approval = proposed(http, nonce)
        route = BASE + "/" + project
        approve = approval | {"choice": "accept"}
        assert http.get(route, headers={"Origin": "http://example.invalid"}).status_code == 403
        assert http.post(route + "/decision", json=approve | {"choice": "later"}).status_code == 422
        assert http.get(route + "/files/observed-report").status_code == 404
        assert roles.calls == ["observed_grouped_selection"]
        # HTTPX Client is thread-safe; both share the already-authenticated cookie.
        barrier = Barrier(2)
        def decide():
            barrier.wait(timeout=8)
            return http.post(route + "/decision", json=approve)
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = [f.result(timeout=16) for f in (pool.submit(decide), pool.submit(decide))]
        assert sorted((a.status_code, b.status_code)) == [200, 409]
        success = next(r.json() for r in (a, b) if r.status_code == 200)
        assert success["status"] == "reported"
        assert roles.calls == ["observed_grouped_selection", "observed_grouped_disposition", "observed_pilot_narrative"]
        item = workspace / "observed-pilot-projects" / project / "run" / "observed-report.v1.json"
        raw = item.read_bytes()
        assert sha256(raw) == success["report_sha256"]
        report = json.loads(raw)
        assert report["cohort"] == "isolated_synthetic"
        assert report["text"].startswith("합성 시험 데이터(실데이터 아님)\n\n")
        chosen = report["blocks"][0]["measured"]
        assert [f["value"] for f in chosen] == [4.5, 3.5]
        file = http.get(route + "/files/observed-report").raise_for_status()
        assert file.content == report["text"].encode("utf-8")
        assert file.headers["content-disposition"] == 'attachment; filename="observed-report.txt"'
        assert file.headers["cache-control"] == "no-store"
        assert file.headers["x-content-type-options"] == "nosniff"
        assert "synthetic_observation" not in file.text and "synth-" not in file.text
        assert not any(report[k] for k in ("model_created", "official_evaluation", "prediction"))


class RoleBranch(RoleFixture):
    def __init__(self, branch):
        super().__init__(narrative="hold" if branch == "narrative_hold" else "report")
        self.branch = branch

    def send(self, context):
        role = context.role
        if self.branch in {"selection_hold", "wrong_selection"} and role == "observed_grouped_selection":
            self.calls.append(role)
            payload = ({"action": "hold", "aggregate": None, "reason": "Need more context."}
                       if self.branch == "selection_hold"
                       else {"action": "predictive_research", "aggregate": None, "reason": None})
            return TransportResult("completed", json.dumps(payload))
        if self.branch == "foreign_evidence" and role == "observed_grouped_disposition":
            self.calls.append(role)
            return TransportResult("completed", json.dumps({"action": "report", "evidence_ids": ["fe" * 32], "reason": None}))
        return super().send(context)


@pytest.mark.parametrize(("branch", "expected", "calls"), [
    ("selection_hold", "held", 1), ("decline", "held", 1), ("wrong_selection", "failed", 1),
    ("foreign_evidence", "failed", 2), ("narrative_hold", "held", 3)])
def test_no_alternative_program_or_report_without_exact_permission(tmp_path, branch, expected, calls):
    roles = RoleBranch(branch)
    workspace = (tmp_path / "pilot").resolve()
    with serve(workspace, roles) as (http, nonce):
        unlock(http, nonce)
        start = http.post(BASE, json=REQ).raise_for_status().json()
        project, offer = start["project_id"], start["offer"]
        route = BASE + "/" + project
        if offer is not None:
            answer = {k: offer[k] for k in ("turn", "offer_sha256", "token")}
            if branch == "decline":
                assert http.get(route + "/files/observed-report").status_code == 404
            result = http.post(route + "/decision", json=answer | {
                "choice": "decline" if branch == "decline" else "accept"}).raise_for_status().json()
        else:
            assert branch in {"selection_hold", "wrong_selection"}
            result = start
        assert result["status"] == expected
        assert len(roles.calls) == calls
        for suffix in ("/files/observed-report", "/files/report", "/files/template", "/files/input"):
            assert http.get(route + suffix).status_code == 404
        assert http.post(route + "/predict", json={}).status_code == 404
        assert not (workspace / "observed-pilot-projects" / project / "run").exists()
        assert "report_sha256" not in result
