"""Opt-in synthetic grouped Studio HTTP probe using the real auth and worker.

The test-only worker mounts the new grouped handler before stock partitioning.
The ordinary multipart upload supplies a small fixture marker (not the source).
After an authenticated opt-in, the app producer mints the real synthetic data
in private memory. No account, live LLM, predictive study, or product report
route changes. Run: python -B tests/qa/studio_grouped_observed_probe.py
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import studio_composite_probe as fixture

PROVIDER = "observed-grouped-qa-only"
PREFIX = "observed-grouped-http-qa-"
MARKER = "isolated synthetic grouped description worker"
STUB = b"fixture_marker\n1\n2\n"
OPT_IN = "QA generate synthetic description only"
GOAL = "Compare the generated recorded measurements."
EXACT = re.compile(r"QA accept ([a-f0-9]{64}) ([a-f0-9]{64})")
CASES = ("report", "hold")
ROLE_NAMES = ["observed_grouped_selection", "observed_grouped_disposition"]
GROUPS = [{"field": "fixture_setting", "domain": ["steady", "alternate"]},
          {"field": "fixture_layout", "domain": ["front", "side"]}]
MEASURES = ["metric_one", "metric_two", "metric_three"]
PLAN = {"action": "aggregate_grouped", "groups": GROUPS, "measures": MEASURES,
        "statistics": ["median", "iqr"]}
fixture.PROBE = Path(__file__).resolve()
fixture.PROVIDER = PROVIDER


def _root():
    root = fixture.workpath()
    if (not root.name.startswith(PREFIX) or root.parent != Path(tempfile.gettempdir()).resolve()
            or (root / ".synthetic-only").read_text("ascii") != MARKER
            or Path(os.environ["HARNESS_REFEREE_LEDGER"]).resolve() != root / "ledger"
            or os.environ.get("OPENAI_API_KEY") or os.environ.get("CODEX_HOME")):
        raise RuntimeError("This handler is only for the private synthetic HTTP test.")
    return root


def _load(path):
    return json.loads(path.read_bytes())


def worker(project):
    from harness import studio_lifecycle, studio_worker
    from harness._artifact_io import json_bytes, sha256, write_atomic_bytes
    from harness.broker.transport import TransportResult, send_attempt
    from harness.contracts.common import canonical_sha256
    from harness.studio_grouped_observed_wire import (
        VisibleGroupedScope, dispatch_grouped_disposition, dispatch_grouped_selection,
        grouped_disposition_context, grouped_selection_context,
    )
    from harness.studio_observed_approval import ObservedApproval, ObservedRoleSelection
    from harness.studio_observed_synthetic_source import SyntheticGroupedDescriptionOptIn, SyntheticObservedStore

    root = _root()
    settings = json.load(sys.stdin)
    if (project.parent != root / "projects" or project.resolve(strict=True) != project
            or settings["provider"] != PROVIDER or "key" in settings or settings.get("prior_intake") is not None):
        raise RuntimeError("Untrusted test project.")
    studio_lifecycle.check_worker(project, settings["generation"])
    meta = _load(project / "meta.json")
    case = meta["name"]
    if (case not in CASES or meta["message"] != GOAL or meta["profile"]["columns"] != ["fixture_marker"]
            or meta["profile"]["rows"] != 2 or meta.get("config") or meta["search_only"] is not True
            or meta["public_research"] is not False):
        raise RuntimeError("Only the test launch marker is accepted.")
    calls = []

    def record(path, item):
        write_atomic_bytes(project / path, json_bytes(item))

    class Role:
        live = False

        def run_spec(self):
            return {"provider": PROVIDER, "model": "scripted", "provider_verified": False}

        def send(self, context):
            calls.append(context.role)
            packet = json.loads(context.messages[1][1])
            if calls == ROLE_NAMES[:1]:
                assert packet == {"goal": GOAL, "groups": GROUPS, "measures": MEASURES}
                return TransportResult("completed", json.dumps({"action": "aggregate_grouped", "aggregate": PLAN,
                                                                 "reason": None}))
            if calls == ROLE_NAMES:
                evidence = packet["evidence"]
                assert packet == {"evidence": _load(project / "qa-measured-facts.json")}
                body = context.messages[1][1]
                assert "synthetic_observation" not in body and "fixture_marker" not in body
                assert "steady" not in body and "alternate" not in body
                assert evidence["buckets"][0]["measures"]["metric_one"]["statistics"] == {"median": 3.5, "iqr": 2.5}
                assert evidence["buckets"][0]["measures"]["metric_three"]["n"] == 5
                assert evidence["prediction"] is False and evidence["official_evaluation"] is False
                response = ({"action": "report", "evidence_ids": [evidence["evidence_id"]], "reason": None}
                            if case == "report" else {"action": "hold", "evidence_ids": None,
                                                       "reason": "Leave these calculations as development evidence."})
                return TransportResult("completed", json.dumps(response))
            raise AssertionError("No other role is authorized by this test.")

    def select(session):
        session.state["messages"].extend([{"role": "user", "text": GOAL},
            {"role": "assistant", "text": f"QA app-generated descriptive corpus, no forecasting. Reply: {OPT_IN}"}])
        if session.wait_for_reply(offer=False)["text"] != OPT_IN:
            raise studio_worker._Stopped("QA synthetic generation declined.")
        consent = canonical_sha256({"project": project.name, "reply": OPT_IN, "turn": session.state["turn"]})
        principal = sha256(("synthetic operator " + project.name).encode())
        store = SyntheticObservedStore(root)
        store.create(project_id=project.name, opt_in=SyntheticGroupedDescriptionOptIn(
            action="generate_grouped_synthetic_description_only", principal_sha256=principal, consent_sha256=consent))
        # Source and approval are re-opened from their durable receipts, not fake permissions.
        source = store.open(project_id=project.name, principal_sha256=principal)
        view = source.private_view()
        scope = VisibleGroupedScope.model_validate({"goal": GOAL, "groups": GROUPS, "measures": MEASURES})
        context = grouped_selection_context(scope)
        reply = send_attempt(session, context)
        selected = dispatch_grouped_selection(reply, scope=scope, offer=lambda plan: plan)
        assert selected.status == "selected" and selected.action == "aggregate_grouped"
        request_sha = canonical_sha256({"role": context.role, "messages": context.messages,
                                        "schema_name": context.schema_name, "schema": context.schema_json})
        approval = ObservedApproval(project, principal_sha256=principal, permission=source)
        exact = ObservedRoleSelection(request_sha256=request_sha, response_sha256=sha256(reply.output.encode()),
                                      plan=selected.result)
        offer = approval.issue(turn=session.state["turn"] + 1, selection=exact, view=view)
        session.state["messages"].append({"role": "assistant", "text":
            "QA exact grouped plan: " + json.dumps(offer.plan.model_dump(mode="json")) + "\n"
            f"QA accept {offer.offer_sha256} {offer.token}"})
        accepted = EXACT.fullmatch(session.wait_for_reply(offer=True)["text"])
        if not accepted:
            raise studio_worker._Stopped("QA exact approval required.")
        approval.decide(turn=offer.turn, offer_sha256=accepted[1], token=accepted[2], choice="accept")
        binding = {"turn": offer.turn, "offer_sha256": offer.offer_sha256}
        evidence = approval.execute(**binding, plan=selected.result, view=view, check_limits=session.remaining)
        record("qa-measured-facts.json", evidence)
        del view
        reloaded_source = store.open(project_id=project.name, principal_sha256=principal)
        report_reader = ObservedApproval(project, principal_sha256=principal, permission=reloaded_source)
        def read(request):
            item = _load(project / "qa-measured-facts.json")
            return report_reader.select_grouped_report(**binding, request=request,
                                                       records={item["evidence_id"]: item})
        ref = evidence["evidence_id"]
        context = grouped_disposition_context(evidence_id=ref, read_bound_evidence=read)
        disposition = dispatch_grouped_disposition(send_attempt(session, context), evidence_id=ref, report=read)
        if disposition.action == "report" and disposition.status == "selected":
            record("qa-report-selection.json", {"evidence_ids": [item["evidence_id"] for item in disposition.result]})
        assert (disposition.status, disposition.action) == (("selected", "report") if case == "report" else ("held", "hold"))
        record("qa-terminal.json", {"role_sequence": calls, "action": disposition.action,
                                   "status": disposition.status, "provider_verified": False})
        # Completed evidence is not a supported product report or stock success.
        raise studio_worker._Stopped("QA grouped disposition completed; production paths not started.")

    def no_pipeline(**_):
        raise AssertionError("Synthetic grouped selection touched predictive/official pipeline.")
    studio_worker.run_pipeline = no_pipeline
    studio_worker._Session.select_tables = select
    studio_worker._transport = lambda _: Role()
    return studio_worker.run(project, settings)


def case_probe(http, root, case):
    draft = fixture.request(http, "upload", files={"file": ("marker.csv", STUB, "text/csv")})
    project = fixture.request(http, "projects", json={"draft": draft["id"], "name": case, "message": GOAL,
                              "search_only": True, "public_research": False, "consent": True,
                              "max_tokens": 100_000, "max_seconds": 120})
    ident = project["id"]
    folder = root / "projects" / ident
    route = f"projects/{ident}"
    answered = []
    deadline = time.monotonic() + 140
    while time.monotonic() < deadline:
        state = http.get("/api/" + route).json()
        if state["status"] not in {"running", "recovering", "waiting"}:
            break
        if state["status"] == "waiting" and state["turn"] not in answered:
            if state["turn"] == 1:
                assert not state["offer"] and OPT_IN in state["messages"][-1]["text"]
                answer = OPT_IN
            else:
                assert state["turn"] == 2 and state["offer"]
                plan_line, answer = state["messages"][-1]["text"].split("\n")
                assert EXACT.fullmatch(answer) and json.loads(plan_line.split(": ", 1)[1]) == PLAN
                assert not (folder / "qa-measured-facts.json").exists()
            fixture.request(http, route + "/reply", json={"turn": state["turn"], "text": answer})
            answered.append(state["turn"])
        time.sleep(.1)
    else:
        fixture.request(http, route + "/cancel", json={})
        raise RuntimeError("Synthetic grouped HTTP probe timed out.")
    assert answered == [1, 2] and not state["report"] and not state["can_predict"]
    assert state["status"] == "failed" and state["error"].startswith("QA grouped disposition completed")
    facts = _load(folder / "qa-measured-facts.json")
    generation = _load(folder / "observed-association-approval.json")
    assert generation["status"] == "consumed" and generation["selection"]["plan"] == PLAN
    assert facts["rows"] == 24 and len(facts["buckets"]) == 4
    terminal = _load(folder / "qa-terminal.json")
    assert terminal == {"role_sequence": ROLE_NAMES, "action": case,
                        "status": "selected" if case == "report" else "held", "provider_verified": False}
    path = folder / "qa-report-selection.json"
    if case == "report":
        assert _load(path)["evidence_ids"] == [facts["evidence_id"]]
    else:
        assert not path.exists()  # no automatic report on hold
    assert not (folder / "run").exists() and not any((root / "ledger").iterdir())
    assert [item.name for item in folder.glob("*.csv")] == ["input.csv"]  # the two-row launch marker only
    assert http.get("/api/" + route + "/files/report").status_code == 404
    assert http.post("/api/" + route + "/predict-current").status_code == 409


def probe():
    for case in CASES:
        with tempfile.TemporaryDirectory(prefix=PREFIX) as temp:
            root = Path(temp).resolve()
            (root / ".synthetic-only").write_text(MARKER, encoding="ascii")
            (root / "ledger").mkdir()
            with fixture.client(root) as http:
                case_probe(http, root, case)
    print(json.dumps({"qa_only": True, "stock_http_authenticated": True, "production_entry": False,
                      "synthetic_issuer": True, "persisted_authorization": True, "measured_evidence": True,
                      "report_selected": True, "no_report_on_hold": True, "raw_source_to_role": False,
                      "forecast": False, "training": False, "official_evaluation": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--server", action="store_true")
    mode.add_argument("--worker", type=Path)
    options = parser.parse_args()
    if options.server:
        _root()
        if os.name != "posix":
            raise RuntimeError("This private synthetic issuer has only POSIX coverage.")
        os.umask(0o077)
        fixture.server()
    elif options.worker:
        sys.exit(worker(options.worker))
    else:
        probe()
