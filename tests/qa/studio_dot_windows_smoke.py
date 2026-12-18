"""Native Windows ACL + actual Studio cancellation before any Dot reply (no provider/fit)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic, sleep
from urllib.request import HTTPCookieProcessor, ProxyHandler, Request, build_opener

# Check out the exact candidate source. No installed Studio account or settings.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from harness import dot_windows_private as private
from harness import studio_dot_assisted
from harness.broker import dot_assisted_transport as relay
from harness.model_lab._kitchen_sandbox import installed_runtime_modules, select_backend


def _status(name):
    print(f"PASS: {name}", flush=True)


def _denied(operation, error=OSError):
    try:
        operation()
    except error:
        return
    raise AssertionError("Expected rejection")


def _check_native(base):
    root = base / "owner"
    with private.private_directory(root, create=True):
        _status("new root created and owner/DACL verified through its pinned NTFS handle")
        mailbox = root / "mailbox"
        with private.private_directory(mailbox, create=True, parent_private=True):
            record = mailbox / "record.json"
            private.write_bytes(record, b'{"synthetic":1}')
            original = record.stat()
            private.write_bytes(record, b'{"synthetic":2}')
            assert not os.path.samestat(original, record.stat())
            assert private.read_bytes(record, limit=64) == b'{"synthetic":2}'
            _status("strict existing-record replacement, unchanged authorization")
            _denied(lambda: root.rename(base / "moved"))
            # Existing paths and default-created (nonexplicit) descendants never
            # become valid by having a permission bit or sharing a parent.
            inherited = mailbox / "ordinary"
            inherited.mkdir()
            inherited_record = mailbox / "ordinary.txt"
            inherited_record.write_bytes(b"not a private record")
            _denied(lambda: private.read_bytes(inherited_record, limit=64))
            _denied(lambda: _enter(inherited))
        _denied(lambda: _enter(root, create=True))
    _status("native TokenUser, protected owner/DACL and atomic replacement; fail-closed negatives")


def _enter(path, **options):
    with private.private_directory(path, **options):
        pass


def _check_studio(base):
    source = base / "fixture.csv"
    source.write_text("units,feature,minutes\n" + "".join(f"{i},{(i*7)%13},{i*3+2}\n" for i in range(80)),
                      encoding="utf-8")
    root = base / "studio"
    if os.name == "posix":  # portable loopback regression calls this function only
        root.mkdir(mode=0o700)
    handshake = []
    goal = "Predict minutes from the numeric observations in this synthetic demonstration."
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(studio_dot_assisted.run, root, source, goal, max_calls=1, max_seconds=45,
                           on_ready=lambda *ready: handshake.append(ready))
        deadline = monotonic() + 25
        while not handshake and monotonic() < deadline and not task.done():
            sleep(.03)
        assert len(handshake) == 1
        origin, launch, project, mailbox = handshake[0]
        opener = build_opener(ProxyHandler({}), HTTPCookieProcessor(CookieJar()))

        def http(path, *, data=None, headers=None):
            request = Request(origin + path, headers=headers or {}, data=data)
            with opener.open(request, timeout=5) as response:
                return json.load(response)

        try:
            assert http("/api/session", data=b"", headers={"x-studio": "1", "x-launch": launch}) == {"ok": True}
            setting = http("/api/settings")
            assert setting["provider"] == "dot_assisted" and not setting["has_key"]
            _status("private Studio ready via actual loopback HTTP")
            ticket_info = None
            while monotonic() < deadline and not task.done():
                if ticket_info := relay.pending(mailbox):
                    break
                sleep(.05)
            assert ticket_info and ticket_info["effort"] == "ultra"
            ticket = ticket_info["ticket"]
            request_raw, digest = relay.claim_envelope(mailbox, ticket)
            assert digest == hashlib.sha256(request_raw).hexdigest()
            envelope = json.loads(request_raw)
            assert envelope["project_id"] == project.name and envelope["model"] == "gpt-6.2-astra"
            assert envelope["messages"] and envelope["schema_json"]
            _denied(lambda: relay.claim_envelope(mailbox, ticket), ValueError)
            stopped = http(f"/api/projects/{project.name}/cancel", data=b"", headers={"x-studio": "1"})
            assert stopped["status"] == "cancelled"
            _denied(lambda: relay.submit(mailbox, ticket, digest, b"{}"), ValueError)
        finally:
            if not task.done():
                with suppress(OSError, ValueError):
                    relay.cancel(mailbox)
        assert task.result(timeout=10) == 0
        state = json.loads((project / "state.json").read_bytes())
        assert state["status"] == "cancelled"
        assert not any((project / "run" / step).exists() for step in ("05_splits", "07_design_run", "08_report"))
    _status("actual Studio HTTP unlock and exact app request; cancel refuses late reply and no model/eval")


def main():
    if sys.platform != "win32":
        sys.exit("Not run: native NTFS and Windows guard are required.")
    try:
        assert select_backend() == "windows_guarded"
        assert installed_runtime_modules(("numpy", "pandas", "sklearn")) == ("numpy", "pandas", "sklearn")
        _status("stock Windows guarded scientific imports")
        with tempfile.TemporaryDirectory(prefix="adw-") as workspace:
            path = Path(workspace).resolve(strict=True)
            _check_native(path)
            _check_studio(path)
    except Exception as exc:
        # Milestones above, exception category only. No raw payload/log/record/path.
        sys.exit(f"FAIL: native Dot Studio smoke ({type(exc).__name__}).")


if __name__ == "__main__":
    main()
