"""Opt-in internal Studio runner: one bounded Dot-assisted local Search, never official evaluation."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import socket
import stat
from threading import Thread
from time import monotonic, sleep, time
from uuid import uuid4

from ._artifact_io import ArtifactIntegrityError, require_plain, write_atomic_bytes, json_bytes
from . import dot_windows_private, studio, studio_desktop, studio_lifecycle, studio_worker
from .contracts.common import canonical_sha256


def _fresh_private_directory(path):
    if os.name != "posix" or not path.is_absolute() or path.resolve() != path:
        raise ValueError("Use a new private local POSIX directory.")
    info = require_plain(path)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700 or any(path.iterdir())):
        raise ValueError("Use an empty directory owned by you with permissions 0700.")


@contextmanager
def _execution_directory(directory):
    if os.name == "nt":
        with dot_windows_private.private_directory(directory, create=True) as path:
            yield path
    else:
        _fresh_private_directory(directory)
        os.umask(0o077)
        yield directory


def _new_child(path):
    if os.name == "nt":
        with dot_windows_private.private_directory(path, create=True, parent_private=True):
            pass
    else:
        path.mkdir(mode=0o700)


def run(directory, source, goal, *, max_calls, max_seconds, on_ready=None, autonomous_research_intake=False,
        _observed_calculation=None, _intake_transmission=None):
    """Keep Windows credentials/settings/paths private; on_ready is an in-process relay hook."""
    if (not source.is_absolute() or source.suffix.casefold() not in {".csv", ".xlsx"} or source.resolve() != source
            or not 1 <= len(goal.strip()) <= 1_000 or not 1 <= max_calls <= 24 or not 30 <= max_seconds <= 3_600):
        raise ValueError("Choose one local CSV or XLSX, a study goal, and bounded calls and time.")
    from .studio_intake_custody import IntakeTransmissionPermit

    if (autonomous_research_intake is True) != (type(_intake_transmission) is IntakeTransmissionPermit):
        raise PermissionError("explicit_metadata_transmission_scope_required")
    if type(autonomous_research_intake) is not bool or (_observed_calculation is not None and (
            autonomous_research_intake is not True or max_calls < 2
    )):
        raise ValueError("Autonomous intake and its role budget must be explicitly set by the local host.")
    with _execution_directory(directory) as private:
        return _run(private, source, goal, max_calls, max_seconds, on_ready,
                    autonomous_research_intake, _observed_calculation, _intake_transmission)


def _run(directory, source, goal, max_calls, max_seconds, on_ready, autonomous_research_intake=False,
         _observed_calculation=None, _intake_transmission=None):
    import uvicorn
    from .broker.dot_assisted_transport import DotAssistedTransport

    os.environ["HARNESS_REFEREE_LEDGER"] = str(directory / "development-only-ledger")
    storage = directory / "projects"
    project_id = uuid4().hex
    project = storage / project_id
    _new_child(storage)
    _new_child(project)
    # Use the same bounded CSV/XLSX intake and storage decision as Studio web upload.
    profile = studio_desktop.prepare_upload([source], project, desktop=False)
    profile.update(filename=source.name[:150], id=project_id)
    generation = uuid4().hex
    meta = dict(id=project_id, name="Dot 지원 · 개발 검증", filename=profile["filename"], profile=profile,
                config={}, created=time(), message=goal.strip(), provider="dot_assisted", model="gpt-6.2-astra",
                effort="ultra", reasoning_effort_policy="as_selected", research_mode="guided", public_research=False,
                search_only=True, max_tokens=None, max_seconds=max_seconds, dot_max_calls=max_calls,
                input_price=None, output_price=None, resume_contract=studio_lifecycle.resume_contract())
    if autonomous_research_intake:
        meta["autonomous_research_intake"] = "v1"
    origin_meta_sha256 = canonical_sha256(meta) if autonomous_research_intake else None
    write_atomic_bytes(project / "meta.json", json_bytes(meta))
    mailbox = directory / "mailbox"
    _new_child(mailbox)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        launch = secrets.token_urlsafe(32)
        app = studio.create_app(storage, origin, launch, dot_only=True)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            start_deadline = monotonic() + 10
            while not server.started and thread.is_alive() and monotonic() < start_deadline:
                sleep(0.04)
            if not server.started:
                raise RuntimeError("The local Studio page could not start.")
            studio_lifecycle.register(project, os.getpid(), generation)
            transport = DotAssistedTransport(mailbox, project_id=project_id, model=meta["model"], effort=meta["effort"],
                                             max_calls=max_calls, max_seconds=max_seconds, max_request_bytes=512_000,
                                             max_response_bytes=96_000, cancel_path=project / "cancel")
            if on_ready is not None:
                on_ready(origin, launch, project, mailbox)
            elif os.name == "posix":
                print(f"STATUS {origin}/#launch={launch}\nPROJECT {project_id}\nMAILBOX {mailbox}", flush=True)
            return studio_worker.run(project, {"provider": "dot_assisted", "generation": generation},
                                     dot_transport=transport, _observed_calculation=_observed_calculation,
                                     _intake_transmission=_intake_transmission,
                                     _intake_origin_meta_sha256=origin_meta_sha256)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-directory", required=True, type=Path,
                        help="Existing private empty POSIX directory; new nonexistent local NTFS path on Windows.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--max-calls", type=int, default=16)
    parser.add_argument("--max-seconds", type=int, default=1_200)
    parser.add_argument("--approve-development-only", action="store_true", required=True,
                        help="Approve exact app requests to Dot; usage and cost unknown, official score disabled.")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.private_directory, args.input, args.goal,
                             max_calls=args.max_calls, max_seconds=args.max_seconds))
    except (ValueError, OSError, ArtifactIntegrityError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
