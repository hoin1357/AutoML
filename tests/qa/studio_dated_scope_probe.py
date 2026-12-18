"""Synthetic, authenticated Studio HTTP positive path through accepted dated split.

No external model calls: test-only roles. Stop at the first Search EDA request,
after the engine validated and registered the compatible split but before fitting.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import studio_composite_probe as http_fixture

ROOT = http_fixture.ROOT
PROVIDER = "dated-scope-http-qa-only"
GOAL = "점검할 대기열을 정하고 싶어요."
CLOCKS = "관측일은 day이고 결과가 확인된 날짜가 실제 done_on 열에 있어요. 시간순으로 개발 검증하세요."
QUESTION = "결과를 확인한 실제 날짜가 기록되어 있나요?"
fact = {"active_date_values_require_split_mode": "chronological",
        "chronological_requires_known_outcome_timing": True}
http_fixture.PROBE = Path(__file__).resolve()
http_fixture.PROVIDER = PROVIDER


def load(path):
    return json.loads(path.read_bytes())


def worker(folder):
    from harness import studio_lifecycle, studio_worker
    from harness.broker.transport import TransportResult

    sys.path.insert(0, str(ROOT / "tests/local"))
    from test_studio_worker import _preview, _research_service

    top = http_fixture.workpath()
    assert folder.parent == top / "projects"
    settings = json.load(sys.stdin)
    assert settings["provider"] == PROVIDER and "key" not in settings
    studio_lifecycle.check_worker(folder, settings["generation"])
    meta = load(folder / "meta.json")
    assert meta["search_only"] is True and meta["public_research"] is False

    class FixtureRole:
        live = False

        def __init__(self):
            self.service = _research_service("2025-03-06", preview=False)
            self.preview = 0

        def run_spec(self):
            return dict(provider=PROVIDER, model="dated-scope-scripted-fixture", provider_verified=False)

        def send(self, context):
            with (folder / "qa-role-sequence.txt").open("a", encoding="ascii") as stream:
                stream.write(context.role + "\n")
            body = json.loads(context.messages[1][1])
            if context.role == "ontology_preview":
                self.preview += 1
                limits = body["evaluation_constraints"]
                assert {k: limits[k] for k in fact} == fact
                assert {"day", "done_on"} <= set(limits["date_shaped_columns"])
                assert "registered_split_mode" not in limits and "config" in meta and not meta["config"]
                if self.preview == 1:
                    return _preview(strategy="clarify", suggested=[], question=QUESTION,
                                    direction="결과 시점이 확인된 경우 날짜별로 나눌 수 있어요.",
                                    origin="", settled="")
                assert self.preview == 2 and CLOCKS in body["goal"]
                return _preview(mode="time", origin="day", settled="done_on", lag=None)
            if context.role == "consultation" and not self.service.contexts:
                hint = next(a["content"] for a in body["artifacts"] if a["kind"] == "ontology_hint")
                limits = hint["evaluation_constraints"]
                assert limits["registered_split_mode"] == "chronological"
                assert limits["registered_split_cannot_change_in_current_study"] is True
            if context.role == "ontology_search_eda":
                return TransportResult("not_configured")  # Do not continue to model design or fit.
            assert context.role in {"consultation", "ontology", "split_designer"}
            return self.service.send(context)

    # Reuse the existing explicit synthetic transport seam, not an LLM or real provider.
    studio_worker._transport = lambda _: FixtureRole()
    return studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake", None))


def probe():
    sys.path.insert(0, str(ROOT / "tests/local"))
    from test_step5_run_pipeline import _write_dataset

    with tempfile.TemporaryDirectory(prefix="dated-scope-http-qa-") as name:
        top = Path(name).resolve()
        (top / ".synthetic-only").touch()
        (top / "ledger").mkdir()
        source = top / "source.csv"
        _write_dataset(source, model=False, outcome_delay=2)
        with http_fixture.client(top) as http:
            draft = http_fixture.request(http, "upload",
                                         files={"file": ("observations.csv", source.read_bytes(), "text/csv")})
            initial = http_fixture.request(http, "projects", json={
                "name": "Synthetic dated scope", "draft": draft["id"], "message": GOAL,
                "consent": True, "public_research": False, "search_only": True,
                "max_tokens": 100000, "max_seconds": 120,
            })
            ident = initial["id"]
            route = "projects/" + ident
            folder = top / "projects" / ident
            answered = []
            deadline = time.monotonic() + 145
            while time.monotonic() < deadline:
                state = http.get("/api/" + route).json()
                if state["status"] not in {"running", "waiting", "recovering"}:
                    break
                if state["status"] == "waiting" and state["turn"] not in answered:
                    text = state["messages"][-1]["text"]
                    if not answered:
                        assert QUESTION in text and not state["offer"]
                        assert not (folder / "run").exists()
                        answer = CLOCKS
                    elif len(answered) == 1:
                        assert not state["offer"]
                        answer = "아침 7시에 최대 3건을 점검합니다."
                    else:
                        assert len(answered) == 2 and state["offer"]
                        answer = "수락"
                    answered.append(state["turn"])
                    http_fixture.request(http, route + "/reply", json={"turn": state["turn"], "text": answer})
                time.sleep(.1)
            else:
                http_fixture.request(http, route + "/cancel", json={})
                raise RuntimeError("The bounded synthetic app probe timed out.")
            assert answered == [1, 2, 3], (answered, state.get("diagnostic"))
            assert (folder / "qa-role-sequence.txt").read_text().splitlines() == [
                "ontology_preview", "ontology_preview", "consultation", "consultation", "ontology",
                "split_designer", "ontology_search_eda",
            ], state.get("diagnostic")
            run = folder / "run"
            summary = load(run / "pipeline_summary.json")
            assert summary["stages"]["intake"]["status"] == "completed"
            assert summary["stages"]["design_splits"]["status"] == "completed"
            parsed = load(run / "05_splits/execution_contract.json")
            assert parsed["origin_col"] == "day" and parsed["target_on_col"] == "done_on"
            assert parsed["split_mode"] == "chronological" and parsed.get("target_maturity_days") is None
            assert parsed["holdout_start"] == "2025-03-06"
            assert load(run / "02_consultation/consultation_receipt.json")["handoff_accepted"] is True
            assert not (run / "07_design_run").exists() and not state["can_predict"]
            assert not (top / "ledger" / "confirmations").exists() and not (top / "ledger" / "holdouts").exists()
    print(json.dumps({"qa_only": True, "explicit_outcome_clock": True, "scope_accepted": True,
                      "compatible_split_validated": True, "training": False, "official_evaluation": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--server", action="store_true")
    modes.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.server:
        http_fixture.server()
    elif args.worker:
        sys.exit(worker(args.worker))
    else:
        probe()
