"""Black-box synthetic QA: real Studio ASGI + worker subprocess; scripted role, never a provider.

Run from the checkout with Python and its Studio dependencies:
  python tests/qa/studio_composite_probe.py --expect baseline
  python tests/qa/studio_composite_probe.py --expect candidate
Baseline is a regression reproduction on 2656e82; candidate is the preview-only contract.
All source/ledger data is generated below a fresh private temp directory.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path(__file__).resolve()
GOAL = ("두 설정값의 조합을 처음 보는 상황에서 처리 시간을 예측하고 싶어요. "
        "온도 구간과 압력 구간은 시작 전에 알고, 같은 두 설정에서 반복한 측정은 항상 같이 묶어 주세요. "
        "처리 시간이 결과이고 측정 뒤의 확인값은 쓰지 마세요.")
FIELDS = ["heat_band", "pressure_band", "replicate", "post_check", "duration"]
SPEC = dict(group_fields=FIELDS[:2], target="duration", unseen_unit="처음 보는 온도와 압력의 조합", excluded_fields=["post_check"])
PROVIDER = "synthetic-intake-only"


def synthetic(variant="origin"):
    # Same combination twice; another legitimate measurement and an explicitly late field.
    cells = [(h, p, r, 10 + r, 38 + h + 2 * p + r) for h in range(12) for p in range(8) for r in (0, 1)]
    if variant == "reordered":
        cells.reverse()
    if variant == "part-overlap":
        cells = cells[:32] + [(h + 40, p, r, c, d + 1) for h, p, r, c, d in cells[32:]]
    if variant == "independent":
        cells = [(h + 80, p + 9, r, c, d + 8) for h, p, r, c, d in cells]
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(cells)
    return buf.getvalue().encode()


def file_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def workpath():
    value = Path(os.environ["GROUP62_QA_TEMP"]).resolve(strict=True)
    assert (value / ".synthetic-only").is_file()
    assert Path(os.environ["HARNESS_REFEREE_LEDGER"]).resolve() == value / "ledger"
    return value


def worker(folder):
    from harness import studio_lifecycle, studio_worker
    from harness.broker.transport import TransportResult
    top = workpath()
    assert folder.is_dir() and folder.parent == top / "projects"
    settings = json.load(sys.stdin)
    assert settings["provider"] == PROVIDER and "key" not in settings
    studio_lifecycle.check_worker(folder, settings["generation"])
    # Test script selector is separate from all customer-visible goals/data in the production flow.
    qa_case = json.loads((folder / "meta.json").read_bytes())["name"].removeprefix("Synthetic combination QA: ")
    assert qa_case in {"none","yes","wrong","exact","reordered","part-overlap","independent","alias-static","list-group"}


    class Role:
        live = False

        def run_spec(self):
            return dict(provider=PROVIDER, model="scripted", provider_verified=False)

        def send(self, ctx):
            with (folder / "qa-role-sequence.txt").open("a", encoding="ascii") as log:
                log.write(ctx.role + "\n")
            if ctx.role != "ontology_preview":
                # No script ever decides a downstream business/evaluation question.
                return TransportResult("unavailable")
            public = json.loads(ctx.messages[1][1])
            assert set(public) <= {"goal", "tables", "retry"}
            assert all(not set(table) - {"number", "columns", "partial", "dates", "ids", "hint"}
                       for table in public["tables"])
            assert FIELDS == public["tables"][0]["columns"]
            reply = dict(mode="composite", composite=SPEC, suggested=[1], roles=["main"], strategy="single",
                         direction="두 설정을 함께 묶어 처음 보는 조합에서 비교할게요.", question="",
                         group="", origin="", settled="", id="", lag=None)
            if qa_case in {"alias-static","list-group"}:
                del reply["composite"]
                reply["mode"] = "static"
                # On an illegal downgrade request, a later plain-static reply must never be solicited.
                attempts = (folder / "qa-role-sequence.txt").read_text("ascii").splitlines()
                if len(attempts) == 1:
                    if qa_case == "alias-static":
                        reply["composite_group_columns"] = FIELDS[:2]
                    else:
                        reply["group_col"] = FIELDS[:2]
            return TransportResult("completed", json.dumps(reply, ensure_ascii=False))

    studio_worker._transport = lambda _: Role()
    return studio_worker.run(folder, settings, prior_intake=settings.pop("prior_intake", None))


def server():
    import uvicorn
    from harness import studio
    top = workpath()

    class TestConnection:
        def __init__(self, root):
            assert root == ROOT

        def public(self):
            return dict(ready=True, provider=PROVIDER, model="scripted", has_key=False)

        def settings(self):
            return dict(provider=PROVIDER, model="scripted", effort="")

    def launch(folder, settings):
        assert folder.parent == top / "projects" and settings["provider"] == PROVIDER
        proc = subprocess.Popen([sys.executable, "-B", str(PROBE), "--worker", str(folder)],
                                stdin=subprocess.PIPE, stdout=sys.stderr, stderr=sys.stderr,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with proc.stdin as pipe:
            studio.lifecycle.register(folder, proc.pid, settings["generation"])
            pipe.write(json.dumps(settings).encode())
        return proc

    studio.Connection = TestConnection
    studio._launch = launch
    os.environ["AUTOML_STUDIO_DIR"] = str(top / "projects")
    original = uvicorn.Server
    def watched(config):
        instance = original(config)
        def stop_at_eof():
            sys.stdin.buffer.read()
            instance.should_exit = True
        threading.Thread(target=stop_at_eof, daemon=True).start()
        return instance
    uvicorn.Server = watched
    # The real main preloads Windows native inference dependencies on its process
    # thread; a bare create_app() server may hang on the first project status GET.
    studio.main()


@contextlib.contextmanager
def client(top):
    import httpx
    # Remove all inherited provider and registry settings. Do not consult native connection/vault.
    allow = {"PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "PROGRAMFILES", "PROGRAMDATA",
             "NUMBER_OF_PROCESSORS", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allow}
    libs = [str(Path(p).resolve()) for p in sys.path if p and Path(p).resolve().name in {"deps", "site-packages"}]
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT / "src"), *libs]), PYTHONUTF8="1",
               HARNESS_PROJECT_ROOT=str(ROOT), HARNESS_REFEREE_LEDGER=str(top / "ledger"),
               GROUP62_QA_TEMP=str(top), AUTOML_NO_BROWSER="1", PYTHONDONTWRITEBYTECODE="1")
    with (top / "server.log").open("ab") as err:
        proc = subprocess.Popen([sys.executable, "-B", str(PROBE), "--server"], env=env, cwd=ROOT,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            mailbox = queue.Queue()
            def read_launch():
                try:
                    for line in proc.stdout:
                        match = re.fullmatch(rb"(http://127\.0\.0\.1:[0-9]{1,5})/#launch=([A-Za-z0-9_-]+)",line.strip())
                        if match:
                            mailbox.put(tuple(v.decode("ascii") for v in match.groups()))
                            return
                finally:
                    mailbox.put(None)
            threading.Thread(target=read_launch, daemon=True).start()
            launch = mailbox.get(timeout=60)
            assert launch, "server startup failed; see private QA server log"
            origin, nonce = launch
            with httpx.Client(base_url=origin, trust_env=False, timeout=40,
                              headers={"Origin": origin, "X-Studio": "1"}) as http:
                assert http.get("/api/projects").status_code == 401
                http.post("/api/session", json={}, headers={"X-Launch":nonce}).raise_for_status()
                assert http.get("/api/settings").json()["provider"] == PROVIDER
                yield http
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            proc.stdout.close()
            assert proc.returncode == 0


def request(http, route, **kwargs):
    r = http.post("/api/" + route, **kwargs)
    r.raise_for_status()
    return r.json()


def stored(top, ident):
    folder = top / "projects" / ident
    files = sorted(f.relative_to(folder).as_posix() for f in folder.rglob("*") if f.is_file())
    roles = folder / "qa-role-sequence.txt"
    return files, roles.read_text("ascii").splitlines() if roles.exists() else []


def main(expect):
    top = Path(tempfile.mkdtemp(prefix="automl-group62-qa-")).resolve()
    (top / ".synthetic-only").touch()
    (top / "ledger").mkdir()
    print("Private isolated output:", top, flush=True)
    def rows(v):
        return list(csv.reader(io.StringIO(synthetic(v).decode())))[1:]
    base = set(map(tuple, rows("origin")))
    assert len(base) == 192 and len({tuple(r[:2]) for r in rows("origin")}) == 96
    assert [len(base & set(map(tuple, rows(v)))) for v in ("reordered","part-overlap","independent")] == [192,32,0]
    trials = {}
    earlier_offer = None
    for how in (["none"] if expect == "baseline" else ["alias-static", "list-group", "yes", "wrong", "exact", "reordered", "part-overlap", "independent"]):
        with contextlib.ExitStack() as stack:
            http = stack.enter_context(client(top))
            raw = synthetic(how)
            draft = request(http, "upload", files={"file": ("experiment.csv", raw, "text/csv")})
            assert draft["rows"] == 192 and draft["columns"] == FIELDS
            state = request(http, "projects", json=dict(name="Synthetic combination QA: " + how, draft=draft["id"],
                            message=GOAL, consent=True, research_mode="legacy", search_only=how != "independent",
                            public_research=False, max_seconds=90, max_tokens=100000))
            ident = state["id"]
            endpoint = "projects/" + ident
            deadline = time.monotonic() + 100
            offered = answered = waiting_reload = False
            while time.monotonic() < deadline:
                state = http.get("/api/" + endpoint).json()
                if state.get("status") not in {"running", "recovering", "waiting"}:
                    break
                if state["status"] == "waiting":
                    question = state["messages"][-1]["text"]
                    match = re.search(r"조합 승인 [0-9a-f]{64}", question)
                    if not match or answered:
                        request(http, endpoint + "/cancel", json={})
                        break
                    offered = True
                    assert all(name in question for name in SPEC["group_fields"] + [SPEC["target"], "post_check"])
                    if how == "exact" and not waiting_reload:
                        # Restart the host with the consenting customer still on the same turn.
                        stack.close()
                        http = stack.enter_context(client(top))
                        still = http.get("/api/" + endpoint).json()
                        assert still["status"] == "waiting" and still["turn"] == state["turn"]
                        assert still["messages"][-1]["text"] == question
                        waiting_reload = True
                    exact = match.group(0)
                    if how == "wrong":
                        assert earlier_offer is not None and earlier_offer != exact
                    text = "네" if how == "yes" else (earlier_offer if how == "wrong" else exact)
                    earlier_offer = exact
                    request(http, endpoint + "/reply", json=dict(turn=state["turn"], text=text))
                    answered = True
                time.sleep(.2)
            else:
                request(http, endpoint + "/cancel", json={})
                raise AssertionError("synthetic intake exceeded time budget")
            for _ in range(100):
                state = http.get("/api/" + endpoint).json()
                if state["status"] not in {"waiting","running","recovering"}:
                    break
                time.sleep(.1)
            files, roles = stored(top, ident)
            assert state.get("status") not in {"waiting", "running", "recovering"}
            trial = dict(project=ident, issued_confirmation=offered, answered=answered, status=state["status"],
                         roles=roles, files=files, can_predict=state.get("can_predict"), source_sha=file_sha(raw))
            trials[how] = trial
            assert not state.get("can_predict") and not state.get("experiments")
            if expect == "baseline":
                assert not offered and roles and set(roles) == {"ontology_preview"} and state["status"] == "failed"
            elif how in {"alias-static", "list-group"}:
                assert not offered and not answered and state["status"] == "failed"
                assert roles == ["ontology_preview"], "malformed grouped scope solicited a replacement plan"
            else:
                assert offered and answered
            assert not any(any(part in f.split("/") for part in ("05_splits", "07_design_run", "holdout", "sealed"))
                           for f in files), "development preview must not materialize future holdout or recipe"
            assert roles and set(roles) == {"ontology_preview"}
            assert not state.get("can_resume") and not state.get("resume_design")
            assert not any(f.is_file() and f.relative_to(top / "ledger").parts[0] != "grouped-development-v1"
                           for f in (top / "ledger").rglob("*")), "unexpected official/referee writes"
            if how in {"exact", "independent"}:
                summary = json.loads((top/"projects"/ident/"run"/"pipeline_summary.json").read_bytes())
                assert summary["status"] == "grouped_preview_only"
                assert summary["holdout"] == {"status":"skipped","reason":"grouped_source_freshness_unverified"}
                assert summary["grouped_preview"] == {"row_count":192,"unit_count":96,"repeated_row_count":96}
                assert state.get("progress", {}).get("status") == "grouped_preview_only"
                assert not state.get("report") and not state.get("predictions")
                assert (top/"ledger"/"grouped-development-v1"/"sources.sqlite3").is_file()
                assert how != "exact" or waiting_reload
                trial["preview_only"] = True
            elif how in {"yes","wrong","alias-static","list-group"}:
                assert not any((top/"ledger").rglob("*.sqlite3"))
            elif how in {"reordered","part-overlap"}:
                assert state["status"] == "failed"
                summary = top/"projects"/ident/"run"/"pipeline_summary.json"
                assert not summary.exists() or json.loads(summary.read_bytes())["status"] != "grouped_preview_only"
            trial["reloaded_while_waiting"] = waiting_reload
            trial["search_only_requested"] = how != "independent"
        # Fresh Studio process + fresh launch nonce + unchanged project directory.
        with client(top) as http:
            again = http.get("/api/" + endpoint).json()
            assert again["id"] == ident and again["status"] == state["status"]
            assert http.post("/api/" + endpoint + "/resume", json={}).status_code == 409
            if how in {"exact","independent"}:
                assert http.get("/api/" + endpoint + "/files/report").status_code in {400, 404, 409}
                assert http.post("/api/" + endpoint + "/predict", files={
                    "file": ("query.csv", b"heat_band,pressure_band\n1,2\n", "text/csv")
                }).status_code == 409
            files2, roles2 = stored(top, ident)
            assert roles2 == roles and files2 == files
            trial["reload_same_status_and_artifacts"] = True
        print(how, json.dumps({k:v for k,v in trial.items() if k != "files"}, ensure_ascii=False), flush=True)
    (top / "check.json").write_text(json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=Path)
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--expect", choices=["baseline", "candidate"])
    ns = ap.parse_args()
    if ns.worker:
        sys.exit(worker(ns.worker.resolve()))
    if ns.server:
        server()
    elif ns.expect:
        main(ns.expect)
