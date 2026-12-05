"""Search-only artifacts and bounded, guarded exploratory Python execution.

The worker accepts the same operations regardless of the design transport.
Invalid development inputs fail closed to a header-only Search CSV.
"""

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import subprocess
import sys
import threading
import time

from harness.broker.injection_guard import _LOCAL_PATH
from .. import referee
from ..design_package import execution_contract_to_referee_recipe
from ..runtime.windows import _runtime_paths
from ..runtime.windows_job import WindowsJob
from .context import _CONTRACT_FIELDS, project_search_feedback


class SearchWorkspace:
    def __init__(self, workspace_dir, development_path=None, package=None, contract=None):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        for name in ("notes", "candidates", "notes/.tmp"):
            self._resolve(name).mkdir(parents=True, exist_ok=True)
        if development_path is not None:
            self.initialize(development_path, package, contract)

    def _resolve(self, path):
        if (not isinstance(path, str) or not path or Path(path).is_absolute()
                or PureWindowsPath(path).drive or path.startswith(("/", "\\"))
                or ".." in path.replace("\\", "/").split("/") or ":" in path):
            raise ValueError("Workspace paths must be relative and cannot traverse parents.")
        lexical = self.workspace_dir / path.replace("\\", "/")
        # A notes junction must never widen the worker's write boundary.
        for part in (lexical, *lexical.parents):
            if part == self.workspace_dir:
                break
            if part.is_symlink() or (part.exists() and getattr(part.lstat(), "st_file_attributes", 0)
                                     & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)):
                raise ValueError("Workspace links are not allowed.")
        result = lexical.resolve()
        if not result.is_relative_to(self.workspace_dir):
            raise ValueError("Path escapes the Search workspace.")
        return result

    def sanitize(self, value):
        if isinstance(value, dict):
            return {self.sanitize(k): self.sanitize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.sanitize(v) for v in value]
        if isinstance(value, str):
            value = re.sub(re.escape(str(self.workspace_dir)), ".", value, flags=re.I)
            value = re.sub(re.escape(self.workspace_dir.as_posix()), ".", value, flags=re.I)
            return re.sub(_LOCAL_PATH.pattern, "<local-path>", value, flags=re.I)
        return value

    def initialize(self, development_path, package, contract):
        import pandas as pd
        from harness.service_ontology.catalog import ServiceOntology
        from harness.service_ontology.linkml_store import to_linkml_yaml

        recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
        columns = list(dict.fromkeys(c for c in (
            *recipe.feature_cols, recipe.target_col, *recipe.time_columns, recipe.group_col, recipe.row_id_col,
        ) if c))
        search = pd.DataFrame(columns=columns)
        try:
            content = Path(development_path).read_bytes()
            if hashlib.sha256(content).hexdigest() == recipe.holdout_sha256:
                raise ValueError("Sealed input is not Search data.")
            # Partition before dtype inference. Static reservation has already
            # happened in prepare_frame; never partition that reservation twice.
            frame = referee.prepare_frame(content, recipe, search_only=True)
            partition = referee._search_development(frame, replace(recipe, confirmation_fraction=None))
            search = partition.loc[:, columns]
        except (ValueError, KeyError, TypeError, OSError):
            pass  # No raw-data fallback, including single-row mock fixtures.
        self._resolve("search_data.csv").write_text(search.to_csv(index=False), encoding="utf-8")
        self._resolve("ontology.yaml").write_text(
            self.sanitize(to_linkml_yaml(ServiceOntology.model_validate(package.ontology))), encoding="utf-8")
        raw = contract.model_dump(mode="json")
        public = {key: raw[key] for key in (*_CONTRACT_FIELDS, "folds", "gate", "secondary_gates", "screen_fold_ids")
                  if key in raw}
        self._resolve("execution_contract.json").write_text(
            json.dumps(self.sanitize(public), ensure_ascii=False, indent=2), encoding="utf-8")

    def sync_candidate(self, bundle, report, recipe, search_output_dir):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", bundle.bundle_id):
            raise ValueError("Invalid saved bundle ID.")
        directory = self._resolve(f"candidates/{bundle.bundle_id}")
        directory.mkdir(exist_ok=True)
        self._resolve(f"candidates/{bundle.bundle_id}/candidate_pipeline.py").write_text(
            self.sanitize(bundle.source_code), encoding="utf-8")
        self._resolve(f"candidates/{bundle.bundle_id}/search_report.json").write_text(
            json.dumps(self.sanitize(project_search_feedback(report, recipe)), indent=2), encoding="utf-8")
        predictions = Path(search_output_dir) / "search_predictions.csv"
        if predictions.is_file() and report.get("stage") == "search":
            self._resolve(f"candidates/{bundle.bundle_id}/search_predictions.csv").write_bytes(predictions.read_bytes())

    def list_files(self):
        files = []
        # os.walk does not follow directory symlinks; resolve every leaf as well.
        for directory, dirs, names in os.walk(self.workspace_dir, followlinks=False):
            safe_dirs = []
            for name in sorted(dirs):
                if name.startswith("."):
                    continue
                try:
                    self._resolve((Path(directory) / name).relative_to(self.workspace_dir).as_posix())
                    safe_dirs.append(name)
                except (ValueError, OSError):
                    continue
            dirs[:] = safe_dirs  # Windows junctions also must not be walked.
            for name in names:
                path = Path(directory) / name
                relative = path.relative_to(self.workspace_dir).as_posix()
                try:
                    checked = self._resolve(relative)
                    if checked.is_file():
                        files.append({"path": relative, "size_bytes": checked.stat().st_size})
                except (ValueError, OSError):
                    continue
        return {"files": sorted(files, key=lambda f: f["path"])[:200]}

    def read_file(self, path, start_line=None, end_line=None):
        resolved = self._resolve(path)
        start = 1 if start_line is None else start_line
        end = start + 199 if end_line is None else end_line
        if type(start) is not int or type(end) is not int or start < 1 or end < start:
            raise ValueError("Invalid line range.")
        limit, content, size, last, total = min(end, start + 399), [], 0, start - 1, 0
        clipped = False
        with resolved.open(encoding="utf-8", errors="replace") as stream:
            for total, line in enumerate(stream, 1):
                if start <= total <= limit and not clipped:
                    safe = self.sanitize(line).encode("utf-8")
                    remaining = 32768 - size
                    part = safe[:remaining].decode("utf-8", errors="ignore")
                    content.append(part)
                    size += len(part.encode("utf-8"))
                    last = total
                    clipped = len(safe) > remaining
        return {"path": resolved.relative_to(self.workspace_dir).as_posix(), "start_line": start,
                "end_line": last, "total_lines": total, "truncated": clipped or total > last,
                "content": "".join(content)}

    def run_python(self, code, *, timeout_seconds=60.0):
        if not isinstance(code, str) or not 0 < len(code) <= 65536:
            raise ValueError("Python code must contain 1 to 65536 characters.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Invalid workspace timeout.")
        worker = Path(__file__).with_name("_workspace_worker.py").read_text(encoding="utf-8")
        temp = self._resolve("notes/.tmp")
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
        env.update({key: str(temp) for key in ("HOME", "TMP", "TEMP", "USERPROFILE")})
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", JOBLIB_MULTIPROCESSING="0")
        bootstrap = ("import os,sys; print(os.getpid(), flush=True); "
                     "gate=sys.stdin.readline(); sys.exit(1) if gate.strip() != 'GO' else None; "
                     f"sys.path[:]={_runtime_paths()!r}; sys.argv[:]=['workspace']; "
                     f"exec(compile({worker!r}, '<workspace-worker>', 'exec'))")
        process, job = None, None
        started = time.monotonic()
        try:
            if sys.platform == "win32":
                job = WindowsJob(4 * 1024**3)
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", bootstrap],
                cwd=self.workspace_dir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            ready, header = threading.Event(), []
            def handshake():
                header.append(process.stdout.readline())
                ready.set()
            reader = threading.Thread(target=handshake, daemon=True)
            reader.start()
            if not ready.wait(timeout_seconds) or not header or not header[0].strip().isdigit():
                raise TimeoutError("Workspace worker startup failed.")
            if job:
                job.assign_pid(int(header[0]))
            stdout, stderr = process.communicate(
                b"GO\n" + json.dumps({"code": code}).encode("utf-8"),
                timeout=max(.01, timeout_seconds - (time.monotonic() - started)),
            )
            exit_code = process.returncode
        except (subprocess.TimeoutExpired, TimeoutError):
            if job:
                job.terminate()
            if process:
                process.kill()
                stdout, stderr = process.communicate()
            else:
                stdout, stderr = b"", b""
            exit_code, stderr = 124, stderr + b"\nWorkspace timeout exceeded."
        finally:
            if process and process.poll() is None:
                process.kill()
                process.wait()
            if job:
                job.close()
        stdout = self.sanitize(stdout.decode("utf-8", errors="replace").replace("\r\n", "\n"))
        stderr = self.sanitize(stderr.decode("utf-8", errors="replace").replace("\r\n", "\n"))
        overflow = len(stdout) > 24576
        if overflow:
            self._resolve("notes/last_eda_output.txt").write_text(stdout, encoding="utf-8")
        return {"exit_code": exit_code, "stdout": stdout[:24576], "stderr": stderr[:24576],
                "truncated": overflow or len(stderr) > 24576,
                "overflow_file": "notes/last_eda_output.txt" if overflow else None,
                "total_output_lines": len(stdout.splitlines()),
                "notes_files": [f["path"] for f in self.list_files()["files"] if f["path"].startswith("notes/")]}
