"""Windows-only guarded execution, for controlled personal/experimental use.

This is not a filesystem namespace, separate OS account, or a hostile multi-tenant
sandbox. Native extensions retain the current account's OS access. Only trusted
host requests and AST-validated candidates belong here.
"""

from collections.abc import Iterable
import json
import math
import os
from pathlib import Path
import shutil
import site
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time

from .common import COMPONENT_EXPORTS, MAX_RESPONSE_BYTES, SandboxError
from .windows_job import WindowsJob


def _runtime_paths():
    # Never copy host sys.path or call site.main(): editable installs and .pth
    # hooks would expose the project. Windows also needs DLLs for stdlib modules.
    base = Path(sys.base_prefix)
    paths = [Path(sysconfig.get_path("stdlib")), base / "DLLs",
             base / f"python{sys.version_info.major}{sys.version_info.minor}.zip"]
    paths += [Path(path) for path in site.getsitepackages() if Path(path).name == "site-packages"]
    return [str(path.resolve()) for path in dict.fromkeys(paths) if path.exists()]


def _worker_environment(root):
    environment = {key: os.environ[key] for key in
                   ("SYSTEMROOT", "COMSPEC", "WINDIR", "OS", "PROCESSOR_ARCHITECTURE")
                   if key in os.environ}
    systemroot = environment.get("SYSTEMROOT", environment.get("WINDIR", r"C:\Windows"))
    environment.update({
        "PATH": os.pathsep.join((str(Path(sys.executable).parent), str(Path(sys.base_prefix)),
                                 str(Path(systemroot) / "System32"))),
        "HOME": str(root / "work"), "TMP": str(root / "tmp"), "TEMP": str(root / "tmp"),
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "JOBLIB_MULTIPROCESSING": "0",
        "PYTHONHASHSEED": "0", "PYTHONUTF8": "1",
    })
    return environment


def _copy_components(root):
    source_root = Path(__file__).resolve().parent.parent / "components"
    target = root / "mlkit" / "harness" / "model_lab" / "components"
    target.mkdir(parents=True)
    for parent in (target.parent, target.parent.parent):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    for source_name, target_name in [("_worker_init.py", "__init__.py"),
                                     *[(name + ".py", name + ".py") for name in COMPONENT_EXPORTS]]:
        source = (source_root / source_name).resolve()
        if source.parent != source_root or not source.is_file():
            raise SandboxError("A safe component source is missing or escapes the component directory.")
        shutil.copyfile(source, target / target_name)


def _run(source, payload, timeout, memory_limit_bytes):
    if sys.platform != "win32":
        raise SandboxError("windows_guarded requires Windows.")
    if not isinstance(timeout, (float, int)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("The kitchen timeout must be a positive finite number.")
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryDirectory(prefix="harness-kitchen-") as directory:
        root = Path(directory)
        for name in ("work", "tmp"):
            (root / name).mkdir()
        _copy_components(root)
        paths = [str(root / "mlkit"), *_runtime_paths()]
        # Read exactly one byte without buffering: dup'ed stdin must not lose
        # prefetched payload bytes. No candidate or third-party import before G.
        bootstrap = (
            "import os, sys, struct, msvcrt; "
            "msvcrt.setmode(0, os.O_BINARY); msvcrt.setmode(1, os.O_BINARY); "
            "os.write(1, struct.pack('!I', os.getpid())); "
            "gate = os.read(0, 1); "
            "sys.exit(1) if gate != b'G' else None; "
            f"sys.path[:] = {paths!r}; sys.argv[:] = ['kitchen']; "
            f"exec({source!r})"
        )
        with WindowsJob(memory_limit_bytes) as job:
            process = None
            reader = writer = None
            ready, done, overflow = threading.Event(), threading.Event(), threading.Event()
            handshake, output, errors = [], bytearray(), []
            try:
                process = subprocess.Popen(
                    [sys.executable, "-I", "-s", "-S", "-P", "-B", "-X", "utf8", "-c", bootstrap],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    cwd=root / "work", env=_worker_environment(root), shell=False,
                    creationflags=subprocess.CREATE_NO_WINDOW, bufsize=0,
                )

                def read_output():
                    try:
                        header = bytearray()
                        while len(header) < 4:
                            part = process.stdout.read(4 - len(header))
                            if not part:
                                raise SandboxError("The Windows worker did not send its startup handshake.")
                            header.extend(part)
                        handshake.append(struct.unpack("!I", header)[0])
                        ready.set()
                        while chunk := process.stdout.read(64 * 1024):
                            if len(output) + len(chunk) > MAX_RESPONSE_BYTES:
                                overflow.set()
                                return
                            output.extend(chunk)
                    except (OSError, ValueError, SandboxError) as exc:
                        errors.append(exc)
                    finally:
                        ready.set()
                        done.set()

                reader = threading.Thread(target=read_output, name="kitchen-response", daemon=True)
                reader.start()
                if not ready.wait(max(0, deadline - time.monotonic())):
                    raise SandboxError("The candidate exceeded its kitchen timeout.")
                if not handshake:
                    raise SandboxError("The Windows worker startup failed.")
                job.assign_pid(handshake[0])

                def write_input():
                    try:
                        # FileIO.write can be short for large pipes.
                        for block in (b"G", payload):
                            view = memoryview(block)
                            while view:
                                count = process.stdin.write(view)
                                if not count:
                                    raise OSError("The worker input pipe closed.")
                                view = view[count:]
                    except (OSError, ValueError) as exc:
                        errors.append(exc)
                    finally:
                        process.stdin.close()

                writer = threading.Thread(target=write_input, name="kitchen-request", daemon=True)
                writer.start()
                if not done.wait(max(0, deadline - time.monotonic())):
                    raise SandboxError("The candidate exceeded its kitchen timeout.")
                if overflow.is_set():
                    raise SandboxError("The kitchen response exceeded its size limit.")
                process.wait(timeout=max(0, deadline - time.monotonic()))
                if process.returncode or errors or not output:
                    raise SandboxError(f"The Windows kitchen failed (exit {process.returncode}).")
                return bytes(output)
            except subprocess.TimeoutExpired as exc:
                raise SandboxError("The candidate exceeded its kitchen timeout.") from exc
            except OSError as exc:
                raise SandboxError("Could not launch the guarded Windows kitchen.") from exc
            finally:
                try:
                    job.terminate()
                finally:
                    if process is not None:
                        # Closing a not-yet-released gate also exits a redirector's
                        # child if startup or assignment failed.
                        if writer is None:
                            process.stdin.close()
                        if process.poll() is None:
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                        for thread in (writer, reader):
                            if thread is not None:
                                thread.join(timeout=5)
                        process.stdin.close()
                        process.stdout.close()


def run_windows_worker(payload: bytes, timeout: float, *, memory_limit_bytes: int = 4 * 1024**3) -> bytes:
    source = (Path(__file__).parent.parent / "_kitchen_worker.py").read_text(encoding="utf-8")
    return _run(source, payload, timeout, memory_limit_bytes)


def installed_windows_modules(modules: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(modules))
    if any(not isinstance(name, str) or not name.isidentifier() for name in requested):
        raise ValueError("Kitchen libraries must be top-level module names.")
    if not requested:
        return ()
    # Use the same Job Object, safe package, environment, and audit hook as workers.
    worker = (Path(__file__).parent.parent / "_kitchen_worker.py").read_text(encoding="utf-8")
    source = worker.rsplit('if __name__ == "__main__":', 1)[0] + f'''
import importlib
with os.fdopen(os.dup(1), "wb") as result:
    with open(os.devnull, "r+b") as null:
        for fd in (0, 1, 2):
            os.dup2(null.fileno(), fd)
    prepare_platform()
    sys.addaudithook(restrict_process_access)
    installed = []
    for name in {requested!r}:
        try:
            importlib.import_module(name)
        except Exception:
            continue
        installed.append(name)
    result.write(json.dumps(installed).encode("utf-8"))
'''
    return tuple(json.loads(_run(source, b"", 45, 4 * 1024**3)))
