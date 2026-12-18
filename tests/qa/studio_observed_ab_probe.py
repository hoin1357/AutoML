"""Synthetic-only Studio HTTP A/B with a pre-partition worker test seam.

Run with the checked-out Studio dependencies:
    python -B tests/qa/studio_observed_ab_probe.py

Real authenticated Studio routes, subprocess lifecycle, upload/profile, reply
turn, and unchanged predictive validation. The new selector is mounted only by
this fixture's child process. A real aggregation can finish, but this does not
provide a product entry point, customer report, real model call, or evaluation.
"""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import studio_composite_probe as fixture

PROVIDER = "observed-ab-qa-only"
PREFIX = "studio-observed-ab-"
MARKER = "observed-association-synthetic-only.v1"
CASES = ("observed-exact", "observed-generic", "observed-wrong", "predictive")
FIELDS = ["observed", "quantity"]
GOAL = "기록된 표의 수량을 어떻게 연구할지 제안해 주세요."
PLAN = dict(action="aggregate", clock="observed", measure="quantity", start="2021-01-01",
            end="2021-03-01", basis="date", group_by="month", statistic="mean")
EXACT = re.compile(r"QA accept ([a-f0-9]{64}) ([a-f0-9]{64})")
OBSERVED_STOP = "QA 관측 집계 완료. 기존 예측 경로는 실행하지 않았습니다."
BAD_STOP = "QA 집계 승인 불일치. 집계하지 않았습니다."
fixture.PROVIDER = PROVIDER
fixture.PROBE = Path(__file__).resolve()


def synthetic():
    rows = [(f"2021-{month:02}-{day:02}", value) for month, value in ((1, 2), (2, 8)) for day in range(1, 7)]
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows([FIELDS, *rows])
    return buf.getvalue().encode()


def _rows(raw):
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))


def _load(path):
    return json.loads(path.read_bytes())


def _fixture_root():
    root = fixture.workpath()
    if (not root.name.startswith(PREFIX) or root.parent != Path(tempfile.gettempdir()).resolve()
            or (root / ".synthetic-only").read_text(encoding="ascii") != MARKER
            or Path(os.environ["HARNESS_REFEREE_LEDGER"]).resolve() != root / "ledger"
            or any(os.environ.get(key) for key in ("OPENAI_API_KEY", "CODEX_HOME"))):
        raise RuntimeError("This worker may run only inside the private synthetic fixture.")
    return root


def worker(folder):
    from harness import studio_lifecycle, studio_overview, studio_worker
    from harness._artifact_io import read_artifact_bytes, sha256, write_atomic_bytes, json_bytes
    from harness.broker.transport import TransportResult, send_attempt
    from harness.contracts.common import canonical_sha256
    from harness.studio_desktop import input_name
    from harness.studio_observed_approval import DescriptionSourceProof, ObservedApproval, ObservedRoleSelection
    from harness.studio_research_selector import SelectorFacts, dispatch_selector, selector_context

    root = _fixture_root()
    if folder.parent != root / "projects" or not folder.is_dir() or folder.resolve(strict=True) != folder:
        raise RuntimeError("The project is not a direct synthetic fixture directory.")
    settings = json.load(sys.stdin)
    if settings["provider"] != PROVIDER or "key" in settings or settings.get("prior_intake") is not None:
        raise RuntimeError("The fixture does not accept live or prior studies.")
    studio_lifecycle.check_worker(folder, settings["generation"])
    meta = _load(folder / "meta.json")
    case = meta["name"]
    assert case in CASES and meta["message"] == GOAL and meta["search_only"] is True
    assert meta["public_research"] is False and not meta.get("config") and meta["profile"]["columns"] == FIELDS
    assert meta["profile"]["dates"] == ["observed"]
    view = read_artifact_bytes(folder / input_name(meta["profile"]), limit=100_000)
    # Do not admit arbitrary bytes, even below a synthetic-only path.
    if _rows(view) != _rows(synthetic()):
        raise RuntimeError("The project does not contain the fixed synthetic input.")
    view_sha = sha256(view)
    capture = folder / "qa-receipt.json"
    calls = []
    stock_outcomes = []
    observed_calls = []
    stock_selector = studio_worker._Session.select_tables
    stock_build = studio_overview.build_config

    class Role:
        live = False

        def run_spec(self):
            return {"provider": PROVIDER, "model": "scripted", "provider_verified": False}

        def send(self, context):
            calls.append(context.role)
            if context.role == "research_program_selector":
                return TransportResult("completed", json.dumps({
                    "action": "predictive_research" if case == "predictive" else "observed_association",
                    "aggregate": None if case == "predictive" else PLAN, "reason": None,
                }))
            if context.role == "ontology_preview" and case == "predictive":
                assert "observed" in json.loads(context.messages[1][1])["tables"][0]["dates"]
                return TransportResult("completed", json.dumps(dict(
                    direction="미래의 결과를 시간순으로 검증합니다.", question="", strategy="single",
                    suggested=[1], roles=["main"], mode="time", origin="observed", settled="",
                    lag=None, group="", id="", composite=None,
                )))
            raise AssertionError("The fixture must not send a downstream training, score, or repair role.")

    def traced_build(profile, options):
        try:
            return stock_build(profile, options)
        except ValueError as error:
            assert options["mode"] == "time" and options["origin"] == "observed"
            assert "결과 확정 날짜 열이나 걸리는 일수" in str(error)
            stock_outcomes.append("outcome_maturity_required")
            raise

    class SyntheticPermission:
        def verify_description_view(self, *, project_id, build_sha256, view_sha256):
            # The fixture creates this one-use study's local receipt below. No
            # application request or outer tool can mint a proof here.
            proof = DescriptionSourceProof.model_validate(_load(folder / "qa-source-claim.json"))
            if (proof.project_id, proof.build_sha256, proof.view_sha256) == (project_id, build_sha256, view_sha256):
                return proof
            return None

    def select(session):
        assert session.project == folder and session.meta["provider"] == PROVIDER
        facts = SelectorFacts.model_validate(dict(goal=GOAL, outcome_availability="unknown",
            visible_columns=[dict(name="observed", kind="date"), dict(name="quantity", kind="number")]))
        context = selector_context(facts)
        reply = send_attempt(session, context)
        body = dict(messages=context.messages, role=context.role, schema=context.schema_name,
                    schema_json=context.schema_json)
        # This receipt binds the synthetic role fixture, not a verified provider.
        request_sha = canonical_sha256(body)
        base = {"qa_only": True, "view_sha256": view_sha, "selector_request_sha256": request_sha}

        def observed(plan):
            if case == "predictive":
                raise AssertionError("The predictive arm reached the observed callback.")
            claim = DescriptionSourceProof(scope="description_only", project_id=folder.name,
                build_sha256=studio_lifecycle.resume_contract(), view_sha256=view_sha,
                claim_sha256=canonical_sha256({"fixture": MARKER, "project": folder.name, "view": view_sha}))
            write_atomic_bytes(folder / "qa-source-claim.json", json_bytes(claim.model_dump(mode="json")))
            approval = ObservedApproval(folder, principal_sha256=sha256(("qa operator " + folder.name).encode()),
                                        permission=SyntheticPermission())
            selected = ObservedRoleSelection(request_sha256=request_sha, response_sha256=sha256(reply.output.encode()),
                                             plan=plan)
            offer = approval.issue(turn=session.state["turn"] + 1, selection=selected, view=view)
            command = f"QA accept {offer.offer_sha256} {offer.token}"
            session.state["messages"].extend([{"role": "user", "text": GOAL}, {"role": "assistant",
                "text": f"QA synthetic descriptive scope only. Exact plan: {json.dumps(plan.model_dump(mode='json'))}\n{command}"}])
            answer = session.wait_for_reply(offer=True)["text"]
            matched = EXACT.fullmatch(answer)
            try:
                if matched is None:
                    raise PermissionError("qa_not_exact")
                approval.decide(turn=offer.turn, offer_sha256=matched[1], token=matched[2], choice="accept")
            except PermissionError:
                assert case != "observed-exact"
                write_atomic_bytes(capture, json_bytes({**base, "selected": "observed_association",
                    "exact_approval": False, "aggregate": None, "calls": calls}))
                raise studio_worker._Stopped(BAD_STOP) from None
            assert case == "observed-exact"
            observed_calls.append(1)
            result = approval.execute(turn=offer.turn, offer_sha256=offer.offer_sha256,
                                      plan=plan, view=view, check_limits=session.remaining)
            # A consumed plan cannot execute again, even with identical input.
            try:
                approval.execute(turn=offer.turn, offer_sha256=offer.offer_sha256,
                                 plan=plan, view=view, check_limits=session.remaining)
            except PermissionError:
                repeat_denied = True
            else:
                raise AssertionError("Fixture unexpectedly repeated the consumed operation.")
            write_atomic_bytes(capture, json_bytes({**base, "selected": "observed_association",
                "exact_approval": True, "aggregate": result, "calls": calls,
                "repeat_denied": repeat_denied, "aggregate_executions": len(observed_calls)}))
            # The stock app has no observed report outcome yet. Do not invent one.
            raise studio_worker._Stopped(OBSERVED_STOP)

        def predictive():
            if case != "predictive":
                raise AssertionError("The observed arm reached the predictive callback.")
            try:
                return stock_selector(session)
            finally:
                write_atomic_bytes(capture, json_bytes({**base, "selected": "predictive_research",
                    "aggregate": None, "calls": calls, "stock_clock_failures": stock_outcomes}))

        dispatch_selector(reply, facts=facts, observed=observed, predictive=predictive)
        raise AssertionError("Neither fixture case may enter the predictive pipeline.")

    # Guard before reservation even if a regression allows selection or an
    # unexpected response to return. This tripwire isn't part of either outcome.
    def no_pipeline(**_):
        raise AssertionError("Synthetic fixture reached the forbidden reserve/train/evaluate pipeline.")

    studio_worker.run_pipeline = no_pipeline
    studio_worker._transport = lambda _: Role()
    studio_worker._Session.select_tables = select
    studio_overview.build_config = traced_build
    return studio_worker.run(folder, settings)


def _case(http, root, case):
    draft = fixture.request(http, "upload", files={"file": ("observed.csv", synthetic(), "text/csv")})
    assert draft["columns"] == FIELDS and draft["rows"] == 12 and draft["dates"] == ["observed"]
    state = fixture.request(http, "projects", json=dict(name=case, draft=draft["id"], message=GOAL,
                             consent=True, public_research=False, search_only=True, max_seconds=90,
                             max_tokens=100_000))
    ident = state["id"]
    folder = root / "projects" / ident
    route = f"projects/{ident}"
    deadline = time.monotonic() + 105
    replied = False
    while time.monotonic() < deadline:
        state = http.get("/api/" + route).json()
        if state["status"] not in {"running", "recovering", "waiting"}:
            break
        if state["status"] == "waiting" and not replied:
            assert case != "predictive" and state["offer"] and state["turn"] == 1
            shown = state["messages"][-1]["text"]
            plan_text, command = shown.split("\n")
            assert json.loads(plan_text.split("Exact plan: ")[1]) == PLAN
            matched = EXACT.fullmatch(command)
            assert matched
            assert not (folder / "qa-receipt.json").exists()
            if case == "observed-generic":
                command = "네"
            elif case == "observed-wrong":
                command = "QA accept " + ("a" if matched[1][0] != "a" else "b") + matched[1][1:] + " " + matched[2]
            fixture.request(http, route + "/reply", json=dict(text=command, turn=state["turn"]))
            replied = True
        time.sleep(.1)
    else:
        fixture.request(http, route + "/cancel", json={})
        raise RuntimeError("Synthetic A/B worker timed out.")
    assert state["status"] == "failed" and not state["can_predict"] and not state["report"]
    assert not (folder / "run").exists()
    assert not any((root / "ledger").iterdir())
    assert http.get("/api/" + route + "/files/report").status_code == 404
    assert http.post("/api/" + route + "/predict-current").status_code == 409
    receipt = _load(folder / "qa-receipt.json")
    if case == "predictive":
        assert not replied and not (folder / "qa-source-claim.json").exists()
        assert receipt["selected"] == "predictive_research" and receipt["aggregate"] is None
        assert receipt["calls"] == ["research_program_selector", "ontology_preview", "ontology_preview"]
        assert receipt["stock_clock_failures"] == ["outcome_maturity_required"] * 2
    else:
        assert replied and state["error"] == (OBSERVED_STOP if case == "observed-exact" else BAD_STOP)
        assert receipt["selected"] == "observed_association" and receipt["calls"] == ["research_program_selector"]
        assert receipt["exact_approval"] is (case == "observed-exact")
        if case == "observed-exact":
            result = receipt["aggregate"]
            assert result["buckets"] == [{"bucket": 1, "n": 6, "value": 2.}, {"bucket": 2, "n": 6, "value": 8.}]
            assert receipt["repeat_denied"] and receipt["aggregate_executions"] == 1
            assert result["descriptive_only"] and not result["official_evaluation"] and not result["prediction"]
        else:
            assert receipt["aggregate"] is None
    return receipt


def probe():
    receipts = {}
    for case in CASES:
        with tempfile.TemporaryDirectory(prefix=PREFIX) as name:
            root = Path(name).resolve()
            (root / ".synthetic-only").write_text(MARKER, encoding="ascii")
            (root / "ledger").mkdir()
            with fixture.client(root) as http:
                receipts[case] = _case(http, root, case)
    assert len({r["view_sha256"] for r in receipts.values()}) == 1
    assert len({r["selector_request_sha256"] for r in receipts.values()}) == 1
    print(json.dumps({"qa_only": True, "authenticated_stock_http": True, "same_staged_input": True,
                      "same_selector_request": True, "observed_computed_once": True,
                      "predictive_clock_required": True, "exact_reply_required": True,
                      "production_entry": False, "report": False, "fit": False, "official_evaluation": False}))


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    modes = options.add_mutually_exclusive_group()
    modes.add_argument("--server", action="store_true")
    modes.add_argument("--worker", type=Path)
    args = options.parse_args()
    if args.server:
        _fixture_root()
        if os.name == "posix":
            os.umask(0o077)
        fixture.server()
    elif args.worker:
        sys.exit(worker(args.worker))
    else:
        probe()
