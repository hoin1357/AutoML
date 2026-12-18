"""Synthetic measured report only, no provider or evaluation."""
import json

import pytest

from harness._artifact_io import sha256
from harness.contracts.common import canonical_sha256
from harness.observed_association import ReportObserved
from harness.observed_grouped_summary import AggregateGroupedObserved
from harness.studio_lifecycle import resume_contract
from harness.studio_observed_approval import DescriptionSourceProof, ObservedApproval, ObservedRoleSelection
from harness.studio_observed_report import NarrativeReceipt, ObservedNarrative, build_grouped_observed_report


@pytest.fixture
def approved(tmp_path):
    raw = ("group,axis_x,axis_y,not_selected\n" +
           "".join(f"AlphaFixture,{i},{i if i < 2 else ''},ROW-MARKER\n" for i in range(1, 7)) +
           "".join(f"BetaFixture,{i},2,ROW-MARKER\n" for i in range(20, 26)) +
           "RareFixture,44,999,SUPPRESSED-ROW\n").encode()
    project = tmp_path / ("1" * 32)
    project.mkdir(mode=0o700)
    scope = dict(project_id=project.name, build_sha256=resume_contract(), view_sha256=sha256(raw))

    class SyntheticPermission:
        def verify_description_view(self, **candidate):
            if scope == candidate:
                return DescriptionSourceProof(scope="description_only", claim_sha256="2" * 64, **scope)
            return None

    app = ObservedApproval(project, principal_sha256="3" * 64, permission=SyntheticPermission())
    plan = AggregateGroupedObserved.model_validate({
        "action": "aggregate_grouped",
        "groups": [{"field": "group", "domain": ["AlphaFixture", "BetaFixture", "RareFixture"]}],
        "measures": ["axis_x", "axis_y"], "statistics": ["median", "range"],
    })
    offer = app.issue(turn=1, view=raw, selection=ObservedRoleSelection(request_sha256="4" * 64,
                           response_sha256="5" * 64, plan=plan))
    args = {"turn": offer.turn, "offer_sha256": offer.offer_sha256}
    app.decide(**args, token=offer.token, choice="accept")
    fact = app.execute(**args, plan=plan, view=raw, check_limits=lambda: None)
    rid = fact["evidence_id"]
    disposition = ReportObserved(action="report", evidence_ids=[rid])
    return app, args, disposition, fact


def _reported(approved, blocks, **receipt_changes):
    app, args, disposition, data = approved
    narrative = ObservedNarrative.model_validate({"action": "report", "blocks": blocks})
    receipt = NarrativeReceipt.model_validate({
        "generation": "6" * 32, "evidence_sha256": canonical_sha256([data]), "plan_sha256": data["plan_sha256"],
        "request_sha256": "7" * 64, "response_sha256": "8" * 64,
        "accepted_action_sha256": canonical_sha256(narrative.model_dump(mode="json")), **receipt_changes,
    })
    return build_grouped_observed_report(app, **args, records={data["evidence_id"]: data}, disposition=disposition,
                                        narrative=narrative, receipt=receipt, check_limits=lambda: None)


def _ref(approved, code=0, **overrides):
    return {"evidence_id": approved[3]["evidence_id"], "group_codes": [code], "measure": "axis_x",
            "statistic": "median", **overrides}


def test_only_llm_selected_exact_measured_facts_and_order(approved):
    result = _reported(approved, [{"kind": "compare", "left": _ref(approved, 1), "right": _ref(approved)}])
    info = json.loads(result)
    assert [item["value"] for item in info["blocks"][0]["measured"]] == [22.5, 3.5]
    assert [item["valid_n"] for item in info["blocks"][0]["measured"]] == [6, 6]
    assert info["coverage"][0]["suppressed_buckets"] == 1
    assert info["model_created"] is info["official_evaluation"] is info["prediction"] is False
    assert all(word not in result for word in (b"AlphaFixture", b"BetaFixture", b"ROW-MARKER", b"SUPPRESSED-ROW"))
    assert b"22.5" in result and b"3.5" in result


@pytest.mark.parametrize("changes", [
    {"group_codes": [2]}, {"measure": "axis_y"}, {"statistic": "iqr"}, {"evidence_id": "9" * 64},
])
def test_suppressed_or_unselected_facts_cannot_get_rendered(approved, changes):
    with pytest.raises(ValueError):
        _reported(approved, [{"kind": "highlight", "fact": _ref(approved, **changes)}])


def test_cross_view_or_unaccepted_action_rejected(approved):
    for name in ("evidence_sha256", "plan_sha256", "accepted_action_sha256"):
        with pytest.raises(ValueError):
            _reported(approved, [{"kind": "coverage", "evidence_id": approved[3]["evidence_id"]}], **{name: "0" * 64})


def test_untrusted_narrative_cannot_add_value_or_free_text(approved):
    for changes in ({"value": 100}, {"text": "invented individual prediction"}):
        with pytest.raises(ValueError):
            _reported(approved, [{"kind": "highlight", "fact": _ref(approved), **changes}])

@pytest.fixture
def pilot(approved):
    from harness import studio_lifecycle
    from harness._artifact_io import json_bytes, write_atomic_bytes
    from harness.studio_observed_report_store import ObservedPilotGrant, ObservedPilotReportStore

    approval, args, disposition, evidence = approved
    project = approval.project
    project.parent.chmod(0o700)
    (project / "run").mkdir(mode=0o700)
    write_atomic_bytes(project / "meta.json", json_bytes({"id": project.name, "name": "Synthetic", "profile": {}}))
    generation = "a" * 32
    studio_lifecycle.register(project, __import__("os").getpid(), generation)
    narrative = ObservedNarrative.model_validate({"action": "report", "blocks": [
        {"kind": "highlight", "fact": _ref(approved)},
    ]})
    receipt = NarrativeReceipt(generation=generation, plan_sha256=evidence["plan_sha256"],
                               evidence_sha256=canonical_sha256([evidence]), request_sha256="4" * 64,
                               response_sha256="5" * 64,
                               accepted_action_sha256=canonical_sha256(narrative.model_dump(mode="json")))
    grant = ObservedPilotGrant(cohort="isolated_synthetic", project_id=project.name, build_sha256=resume_contract(),
                               source_claim_sha256="2" * 64, approval_turn=args["turn"],
                               offer_sha256=args["offer_sha256"], evidence_ids=disposition.evidence_ids, receipt=receipt)
    scope = {"grant": grant}

    def lookup(candidate):
        return scope["grant"] if candidate == project else None

    def state(status, generation=generation):
        write_atomic_bytes(project / "state.json", json_bytes({"status": status, "generation": generation}))

    state("running")
    store = ObservedPilotReportStore(project.parent, project_id=project.name, verify_grant=lookup)

    def publish():
        return store.publish(approval, disposition=disposition, records={evidence["evidence_id"]: evidence},
                             narrative=narrative, receipt=receipt, check_limits=lambda: None)
    return project, state, store, publish, scope, lookup


_SITE = "http://127.0.0.1:19395"
_LAUNCH = "synthetic-native-internal-only"


def _client(storage, store=None):
    from fastapi.testclient import TestClient
    from harness.studio import create_app

    return TestClient(create_app(storage, _SITE, _LAUNCH, dot_only=True, observed_report_store=store),
                      base_url=_SITE)


def _auth(browser):
    assert browser.post("/api/session", json={}, headers={"x-studio": "1", "x-launch": _LAUNCH}).status_code == 200


def _observed(project):
    return f"/api/projects/{project.name}/files/observed-report"


def test_synthetic_real_authenticated_observed_download_is_exact_and_separate(pilot):
    project, state, store, publish, scope, _ = pilot
    digest = publish()
    file = project / "run" / "observed-report.v1.json"
    raw = file.read_bytes()
    assert sha256(raw) == digest
    with _client(project.parent, store) as browser:
        assert browser.get(_observed(project)).status_code == 401
        _auth(browser)
        assert browser.get(_observed(project)).status_code == 404  # measured, not completed
        state("completed")
        result = browser.get(_observed(project), params={"inline": True})
        assert result.status_code == 200 and result.content == json.loads(raw)["text"].encode("utf-8")
        assert result.headers["content-type"] == "text/plain; charset=utf-8"
        assert result.headers["content-disposition"] == 'attachment; filename="observed-report.txt"'
        assert result.headers["cache-control"] == "no-store" and result.headers["x-content-type-options"] == "nosniff"
        assert b"3.5" in result.content and b"ROW-MARKER" not in result.content
        assert browser.get(f"/api/projects/{project.name}/files/report").status_code == 404
        foreign = project.with_name("b" * 32)
        foreign.mkdir(mode=0o700)
        assert browser.get(_observed(foreign)).status_code == 404
        scope["grant"] = None
        assert browser.get(_observed(project)).status_code == 404  # authorization revoked
    with pytest.raises(PermissionError):
        publish()
    assert file.read_bytes() == raw


@pytest.mark.parametrize("without_release", ["hold", "wrong_claim", "restart", "altered", "generation", "disabled"])
def test_no_report_from_hold_untrusted_source_or_tampered_artifact(pilot, without_release):
    from harness._artifact_io import json_bytes
    from harness.studio_observed_report_store import ObservedPilotReportStore

    project, state, store, publish, scope, lookup = pilot
    destination = project / "run" / "observed-report.v1.json"
    if without_release == "wrong_claim":
        scope["grant"] = scope["grant"].model_copy(update={"source_claim_sha256": "f" * 64})
        with pytest.raises(PermissionError):
            publish()
        assert not destination.exists()
    elif without_release == "hold":
        scope["grant"] = None
        assert not destination.exists()
    else:
        publish()
        if without_release == "restart":
            store = ObservedPilotReportStore(project.parent, project_id=project.name, verify_grant=lookup)
        elif without_release == "disabled":
            store = None
        elif without_release == "altered":
            item = json.loads(destination.read_bytes())
            item["text"] += "tampered"
            destination.write_bytes(json_bytes(item))
    state("completed", generation="f" * 32 if without_release == "generation" else "a" * 32)
    with _client(project.parent, store) as browser:
        _auth(browser)
        assert browser.get(_observed(project)).status_code == 404


def test_existing_forecast_download_routes_use_unchanged_predictive_capability(tmp_path, monkeypatch):
    from harness import studio

    project = tmp_path / ("6" * 32)
    report = project / "run" / "08_report"
    report.mkdir(parents=True)
    template = b"date,known_input\n"
    prediction = b"date,message\n2030-01-01,synthetic-existing-file\n"
    (report / "input_template.csv").write_bytes(template)
    (project / "predictions").mkdir()
    ident = "7" * 32
    (project / "predictions" / f"{ident}.csv").write_bytes(prediction)
    monkeypatch.setattr(studio, "_details", lambda _: {"report": True, "can_predict": True,
                                                      "predictions": [{"id": ident}]})
    with _client(tmp_path) as browser:
        _auth(browser)
        root = f"/api/projects/{project.name}/files"
        assert browser.get(f"{root}/template").content == template
        assert browser.get(f"{root}/{ident}").content == prediction
        assert browser.get(f"{root}/observed-report").status_code == 404
