"""QA-only stock Studio, real private parent pipe and native Windows reply files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import tempfile
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from studio_clarification_windows_smoke import _NoProvider, _question, _sha, _strict_acl
from hosted_dot_studio_worker import _LocalStudio, _OperatorOffer, _runtime_limits
from harness import hosted_clarification as lane, dot_windows_private as private, studio
from harness._artifact_io import json_bytes, read_json
from harness.broker.hosted_dot_sidecar import PipeCarrier
from harness.studio_hosted_clarification_binding import HostedClarificationBinding
from harness.studio_worker import _DotSearchSession
import uvicorn


def probe(project, binding, carrier, expiry):
    generation = "9" * 32
    meta, _, answer, _ = _question(project, generation)
    state = {"status": "running", "offer": False, "turn": 1, "generation": generation,
             "messages": [{"role": "user", "text": "Synthetic QA only."}], "tokens": 0, "waited_seconds": 0}
    worker = _DotSearchSession(project, meta, _NoProvider(), state)
    worker.first_message = None
    binding.bind(project, generation)
    launch = secrets.token_urlsafe(32)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        app = studio.create_app(project.parent, origin, launch, dot_only=True, clarification_authority=binding.authority,
                                clarification_project_id=project.name)
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, log_level="critical", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        watching = pool.submit(worker.answer, "Synthetic app worker wait only.")
        thread.start()
        try:
            cap = monotonic() + 10
            while monotonic() < cap and not watching.done():
                if server.started and (project / "state.json").exists() and read_json(project / "state.json")["status"] == "waiting":
                    break
                sleep(.025)
            assert server.started and not watching.done()
            client = _LocalStudio(origin, launch, project)
            assert client.project_status()["status"] == "waiting"
            try:
                client._get("/api/projects/" + project.name + "/reply", post=True,
                            payload={"turn": 2, "text": "synthetic premature text"})
            except HTTPError as exc:
                assert exc.code == 409
            else:
                raise AssertionError("Legacy text entered a pre-armed project")
            assert not (project / lane.CLAIM).exists()
            # Establish the carrier's ordinary-role sequence without any model
            # invocation. No QA control packet is handed to a running model.
            ticket = "b" * 32
            marker = json_bytes({"ticket": ticket, "project_id": project.name, "role": "consultation",
                                 "model": "gpt-6.2-astra", "effort": "ultra", "expires_at": expiry,
                                 "messages": [["user", "Synthetic wire marker only"]], "schema_json": "{}",
                                 "schema_name": "Fixture", "requested_max_output_tokens": None})
            assert json.loads(carrier.exchange(ticket, _sha(marker), marker, expiry, watching.done)) == {"fixture": True}
            driver = _OperatorOffer(client, carrier, project, 0, expiry, clarification=binding)
            assert driver.on_idle(watching.done)
            assert watching.result(timeout=8) == answer["answer_text"].strip()
            claim = project / lane.CLAIM
            reply = project / "reply-2.json"
            assert _strict_acl(claim, claim.read_bytes()) and _strict_acl(reply, reply.read_bytes())
            assert read_json(reply) == {"text": answer["answer_text"].strip()}
            assert not any((project / "run" / name).exists() for name in ("05_splits", "07_design_run", "08_report"))
        finally:
            if not watching.done():
                (project / "cancel").touch()
                with suppress(Exception):
                    watching.result(timeout=8)
            server.should_exit = True
            thread.join(timeout=8)
            lane.clear_clarification_release(project)
        assert not thread.is_alive()


def main():
    try:
        assert os.name == "nt" and os.environ["AUTOML_HOSTED_MAX_CLARIFICATIONS"] == "1"
        assert not any(value and any(word in name.upper() for word in ("TOKEN", "PASSWORD", "API_KEY", "SECRET"))
                       for name, value in os.environ.items())
        limits = _runtime_limits()
        carrier = PipeCarrier(sys.stdin.buffer, sys.stdout.buffer, max_clarifications=1)
        project_id, scope = carrier.read_clarification_init(int(os.environ["AUTOML_HOSTED_EXPIRES_AT"]))
        with tempfile.TemporaryDirectory(prefix="clarification-binding-qa-") as scratch:
            parent = Path(scratch).resolve(strict=True)
            with private.private_directory(parent / "qa-owner", create=True) as root:
                with private.private_directory(root / "projects", create=True, parent_private=True) as storage:
                    with private.private_directory(storage / project_id, create=True, parent_private=True) as project:
                        probe(project, HostedClarificationBinding(project_id, scope), carrier, limits[1])
        carrier._write_frame({"op": "fixture-complete", "aclVerified": True, "stockWorkerReturned": True})
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
