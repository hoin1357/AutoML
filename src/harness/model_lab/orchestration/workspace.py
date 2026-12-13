"""Search-only artifacts and bounded, guarded exploratory Python execution.

The worker accepts the same operations regardless of the design transport.
Invalid development inputs fail closed to a header-only Search CSV.
"""

import csv
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import stat
import subprocess
import sys
import threading
import time

from harness.broker.injection_guard import _LOCAL_PATH, InjectionBlocked, validate_output
from .. import referee
from ..design_package import execution_contract_to_referee_recipe
from ..runtime.paths import host_runtime_paths
from ..runtime.windows_job import WindowsJob
from ._workspace_worker import ALLOWED, STATIC_DENIAL_EXIT_CODE, STATIC_DENIAL_FIELDS, static_denial_tokens
from .context import _CONTRACT_FIELDS, project_search_feedback, runtime_column_visibility, search_workspace_columns


_PIPE_CAPTURE_LIMIT = 1_000_000
_OUTPUT_PREVIEW_LIMIT = 24576
_RUNTIME_HINTS = {
    "KeyError": "Check the Search CSV header. lab.residuals uses actual, predicted or predicted_prob, residual and abs_error.",
    "FileNotFoundError": "Check the relative path using list_files.",
    "PermissionError": "Use approved imports and workspace files. Only notes are writable.",
    "NameError": "Define variables and imports in this call. Python state is not shared.",
    "TypeError": "Check operand types and function arguments on the indicated line.",
    "ValueError": "Check shapes, numeric conversions and missing values.",
    "IndexError": "Check array bounds and the count of non-missing rows after each filter. "
                  "Skip indexing and quantiles for empty groups. Report their count and a null metric.",
    "AttributeError": "Check object type and attribute names.",
    "SyntaxError": "Correct Python syntax on the indicated line.",
    "IndentationError": "Correct indentation on the indicated line.",
    "ZeroDivisionError": "Check for empty groups and zero denominators.",
    "ModuleNotFoundError": "Use installed modules from the allowed list.",
    "ImportError": "Check the imported symbol and module.",
    "MemoryError": "Reduce input columns or intermediate arrays.",
}
_TYPE_ERROR_HINTS = {
    "nullable_value": "A missing value cannot be used as a boolean. Check isna() and define missing "
                      "cases for masks. For numeric arrays use to_numpy(dtype=float, na_value=np.nan) "
                      "and check the valid count before summarizing. Do not silently replace missing values with zero.",
    "text_numeric_mismatch": "Text used in a numeric operation. For measurements, import pandas as pd and use "
                             "x = pd.to_numeric(series, errors='coerce') before the operation. "
                             "Check x.isna().sum(). Compare IDs as text.",
    "invalid_metric_type": "Use numeric scalars in emit. For a series or boolean condition, "
                           "try emit(len(df), mean_x=df.x.mean(), count=(df.x > 0).sum()).",
}


def _unique_metrics(pairs):
    metrics = dict(pairs)
    if len(metrics) != len(pairs):
        raise ValueError("Duplicate metric names.")
    return metrics


def _aggregate_stdout(output):
    """Limit accidental row dumps. This does not verify the submitted aggregation."""
    try:
        metrics = json.loads(output, object_pairs_hook=_unique_metrics)
    except (ValueError, RecursionError):
        return None, "single_json_object_required"
    if not isinstance(metrics, dict):
        return None, "single_json_object_required"
    normalized = False
    n = metrics.get("n")
    if type(n) is float and n.is_integer() and 0 <= n < 2**53:
        metrics["n"] = int(n)
        normalized = True
    if type(metrics.get("n")) is not int or metrics["n"] < 0:
        return None, "nonnegative_integer_n_required"
    if metrics["n"] < 2 and len(metrics) > 1:
        return None, "multiple_rows_required_for_metrics"
    for name, value in metrics.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
            return None, "invalid_metric_name"
        if type(value) is float and math.isnan(value):
            metrics[name] = None
            normalized = True
        elif not (value is None or type(value) is int or type(value) is float and math.isfinite(value)):
            return None, "finite_numeric_scalars_or_null_required"
    return json.dumps(metrics, separators=(",", ":")), normalized


def _contains_complete_search_row(path, start, end):
    if end < start:
        return False
    with path.open(encoding="utf-8", errors="replace") as stream:
        rows = csv.reader(islice(stream, end), strict=True)
        try:
            next(rows, None)  # The header may span multiple physical lines.
            while rows.line_num < end:
                first_line = rows.line_num + 1
                row = next(rows, None)
                if row is None:
                    break
                if row and first_line >= start:
                    return True
        except csv.Error:
            pass  # The visible slice can end midway through a quoted record.
    return False


class _PipeCapture:
    def __init__(self, tail_size=0):
        self.prefix = bytearray()
        self.tail = b""
        self.tail_size = tail_size
        self.size = 0

    def read(self, stream):
        with stream:
            while chunk := stream.read(64 * 1024):
                self.size += len(chunk)
                self.prefix.extend(chunk[:_PIPE_CAPTURE_LIMIT - len(self.prefix)])
                if self.tail_size:
                    self.tail = (self.tail + chunk)[-self.tail_size:]


class SummaryTooLarge(ValueError):
    """A live CSV summary exceeds the response budget, regardless of the line range."""


class SearchWorkspace:
    def __init__(self, workspace_dir, development_path=None, package=None, contract=None, *,
                 ontology=None, aggregate_only=False):
        self.aggregate_only = aggregate_only
        self.utc_columns = []
        self._last_static_denial = None
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        for name in ("notes", "candidates", "notes/.tmp"):
            self._resolve(name).mkdir(parents=True, exist_ok=True)
        if development_path is not None:
            self.initialize(development_path, package, contract, ontology=ontology)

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

    def write_ontology(self, ontology):
        from harness.service_ontology.linkml_store import to_linkml_yaml

        self._resolve("ontology.yaml").write_text(self.sanitize(to_linkml_yaml(ontology)), encoding="utf-8")

    def write_observations(self, ontology):
        """One approved observation per physical line, for targeted read_file calls."""
        rows = (item.model_dump(mode="json", include={"topic", "kind", "summary", "evidence",
                                                       "related_properties"})
                for item in ontology.observations)
        with self._resolve("observations.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(self.sanitize(row), ensure_ascii=False, separators=(",", ":")) + "\n")

    def initialize(self, development_path, package, contract, *, ontology=None):
        import pandas as pd
        from harness.service_ontology.catalog import ServiceOntology

        recipe = referee.parse_recipe(execution_contract_to_referee_recipe(contract))
        columns = search_workspace_columns(recipe)
        search = pd.DataFrame(columns=columns)
        try:
            content = development_path if isinstance(development_path, bytes) else Path(development_path).read_bytes()
            if hashlib.sha256(content).hexdigest() in recipe.holdout_digests:
                raise ValueError("Sealed input is not Search data.")
            # Partition before dtype inference. Static reservation has already
            # happened in prepare_frame; never partition that reservation twice.
            frame = referee.prepare_frame(content, recipe, search_only=True)
            projected = referee.search_prediction_view(frame, recipe)
            projected_search = frame.loc[:, columns].reset_index(drop=True)
            for column in recipe.feature_cols:
                projected_search[column] = projected[column]
            search = projected_search
        except (ValueError, KeyError, TypeError, OSError):
            pass  # No raw-data fallback, including single-row mock fixtures.
        # Describe the exported time representation, which may differ from the
        # uploaded file. Only share schema metadata, never sample timestamps.
        self.utc_columns = [name for name, dtype in search.dtypes.items()
                            if isinstance(dtype, pd.DatetimeTZDtype) and str(dtype.tz) == "UTC"]
        search.to_csv(self._resolve("search_data.csv"), index=False, encoding="utf-8")
        self.write_ontology(ontology if ontology is not None else ServiceOntology.model_validate(package.ontology))
        raw = contract.model_dump(mode="json")
        public = {key: raw[key] for key in (*_CONTRACT_FIELDS, "folds", "gate", "secondary_gates", "screen_fold_ids")
                  if key in raw and key != "holdout_sha256"}
        public.update(runtime_column_visibility(recipe))
        public["search_data_availability"] = {
            "predictors": "masked_at_each_prediction_origin",
            "history": "Candidate pipelines can use their bounded history_df for authorized later publications."
        }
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
                if name.startswith(".") or (self.aggregate_only and name.casefold() == "notes"):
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
                        item = {"path": relative, "size_bytes": checked.stat().st_size}
                        if relative == "search_data.csv" and self.utc_columns:
                            item["utc_timestamp_columns"] = self.utc_columns
                        files.append(item)
                except (ValueError, OSError):
                    continue
        return {"files": sorted(files, key=lambda f: f["path"])[:200]}

    def read_file(self, path, start_line=None, end_line=None, *, max_bytes=32768, track_search_reads=False):
        resolved = self._resolve(path)
        start = 1 if start_line is None else start_line
        end = start + 199 if end_line is None else end_line
        if type(start) is not int or type(end) is not int or start < 1 or end < start:
            raise ValueError("Invalid line range.")
        if self.aggregate_only:
            relative = resolved.relative_to(self.workspace_dir)
            if not resolved.is_file() or relative.parts[0].casefold() == "notes":
                raise ValueError("Read a published Search workspace file. Notes are local only.")
            if resolved.suffix.casefold() == ".csv":
                # Count logical records, including quoted fields spanning physical lines.
                with resolved.open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.reader(stream)
                    columns = next(reader, [])
                    missing = dict.fromkeys(columns, 0)
                    count = 0
                    for row in reader:
                        if row:
                            count += 1
                            for name, value in zip(columns, row, strict=True):
                                missing[name] += not value
                summary = json.dumps({"rows": count, "missing_by_column": missing}, ensure_ascii=False)
                if len(summary.encode("utf-8")) > max_bytes:
                    raise SummaryTooLarge("CSV summary too large. Select aggregate metrics using run_python.")
                result = {"path": relative.as_posix(), "content": summary, "aggregate_only": True}
                if track_search_reads:
                    result["search_rows_consumed"] = count > 0 and resolved == self.workspace_dir / "search_data.csv"
                return result
        limit, content, size, last, last_complete, total = min(end, start + 399), [], 0, start - 1, start - 1, 0
        clipped = False
        with resolved.open(encoding="utf-8", errors="replace") as stream:
            for total, line in enumerate(stream, 1):
                if start <= total <= limit and not clipped:
                    safe = self.sanitize(line).encode("utf-8")
                    remaining = max_bytes - size
                    part = safe[:remaining].decode("utf-8", errors="ignore")
                    content.append(part)
                    size += len(part.encode("utf-8"))
                    last = total
                    clipped = len(safe) > remaining
                    if not clipped:
                        last_complete = total
        result = {"path": resolved.relative_to(self.workspace_dir).as_posix(), "start_line": start,
                  "end_line": last, "total_lines": total, "truncated": clipped or total > last,
                  "content": "".join(content)}
        if track_search_reads:
            result["search_rows_consumed"] = (
                resolved == self.workspace_dir / "search_data.csv"
                and _contains_complete_search_row(resolved, start, last_complete)
            )
        return result

    def run_python(self, code, *, timeout_seconds=60.0, track_search_reads=False):
        if not isinstance(code, str) or not 0 < len(code) <= 65536:
            raise ValueError("Python code must contain 1 to 65536 characters.")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Invalid workspace timeout.")
        if self.aggregate_only and self._last_static_denial and self._last_static_denial[0] == code:
            # Static denials do not depend on files or prior executions. Runtime errors may change.
            return {**self._last_static_denial[1], "hint": "Repeated denial. Change the blocked operation or name.",
                    **({"search_rows_consumed": False} if track_search_reads else {})}
        worker = str(Path(__file__).resolve().with_name("_workspace_worker.py"))
        temp = self._resolve("notes/.tmp")
        env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR") if key in os.environ}
        env.update({key: str(temp) for key in ("HOME", "TMP", "TMPDIR", "TEMP", "USERPROFILE")})
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", JOBLIB_MULTIPROCESSING="0")
        bootstrap = ("import os,sys; print(os.getpid(), flush=True); "
                     "gate=sys.stdin.readline(); sys.exit(1) if gate.strip() != 'GO' else None; "
                     f"sys.path[:]={host_runtime_paths()!r}; sys.argv[:]=['workspace']; "
                     f"exec(compile(open({worker!r}, 'rb').read(), '<workspace-worker>', 'exec'))")
        process, job = None, None
        readers, writer = [], None
        read_marker = secrets.token_hex(16) if track_search_reads else None
        stdout_capture = _PipeCapture()
        stderr_capture = _PipeCapture(tail_size=128 if self.aggregate_only or read_marker else 0)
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
                try:
                    header.append(process.stdout.readline(32))
                finally:
                    ready.set()
            startup = threading.Thread(target=handshake, daemon=True)
            readers.append(startup)
            startup.start()
            if not ready.wait(timeout_seconds) or not header or not header[0].strip().isdigit():
                raise TimeoutError("Workspace worker startup failed.")
            if job:
                job.assign_pid(int(header[0]))

            def send_request():
                try:
                    with process.stdin:
                        process.stdin.write(b"GO\n" + json.dumps({
                            "code": code, "search_read_marker": read_marker, "aggregate_only": self.aggregate_only,
                        }).encode("utf-8"))
                except OSError:
                    pass

            for stream, capture in ((process.stdout, stdout_capture), (process.stderr, stderr_capture)):
                reader = threading.Thread(target=capture.read, args=(stream,), daemon=True)
                readers.append(reader)
                reader.start()
            writer = threading.Thread(target=send_request, daemon=True)
            writer.start()
            exit_code = process.wait(timeout=max(.01, timeout_seconds - (time.monotonic() - started)))
        except (subprocess.TimeoutExpired, TimeoutError):
            if job:
                job.terminate()
            exit_code = 124
        finally:
            if process and process.poll() is None:
                process.kill()
                process.wait()
            if job:
                job.close()
            for reader in readers:
                reader.join()
            if writer:
                writer.join()
            if process:
                for stream in (process.stdin, process.stdout, process.stderr):
                    stream.close()

        stdout, stderr = stdout_capture.prefix, stderr_capture.prefix
        stderr_size = stderr_capture.size
        extra = {}
        if read_marker is not None:
            marker = read_marker.encode("ascii")
            suffix = next((marker + newline for newline in (b"\r\n", b"\n")
                           if stderr_capture.tail.endswith(marker + newline)), None)
            extra["search_rows_consumed"] = exit_code == 0 and suffix is not None
            if suffix is not None:
                stderr_size -= len(suffix)
                stderr = stderr[:stderr_size]
        if exit_code == 124:
            stderr += b"\nWorkspace timeout exceeded."
        denied = exit_code == STATIC_DENIAL_EXIT_CODE
        if denied:
            try:
                diagnostics = json.loads(stderr)
            except (TypeError, ValueError):
                diagnostics = {}
            if not isinstance(diagnostics, dict):
                diagnostics = {}
            reason_code, line = diagnostics.get("reason_code"), diagnostics.get("line")
            if (type(reason_code) is str and reason_code in STATIC_DENIAL_FIELDS
                    and type(line) is int and 1 <= line <= len(code.splitlines())):
                extra.update(reason_code=reason_code, line=line, allowed_modules=sorted(ALLOWED))
                if reason_code == "unsafe_attribute_access":
                    extra["hint"] = ("Only access published columns by label, e.g. df['column_name']. "
                                     "Do not access private attributes or set object attributes.")
                tokens = static_denial_tokens(reason_code, diagnostics)
                try:
                    validate_output(tokens, "")
                except InjectionBlocked:
                    pass
                else:
                    extra.update(tokens)
            stdout, stderr = b"", b""
        if self.aggregate_only:
            # Worker tracebacks may contain raw cell values. Keep only host diagnostics.
            metrics = None
            if exit_code == 0:
                if stdout_capture.size > _OUTPUT_PREVIEW_LIMIT:
                    issue = "aggregate_exceeds_24576_bytes"
                else:
                    metrics, issue = _aggregate_stdout(stdout)
                if metrics is None:
                    exit_code = 1
                    extra.update(reason_code=issue, hint="Print once using emit(len(df), mean_x=df.x.mean()). "
                                 "Use short ASCII metric names starting with a letter. No lists or strings.")
                    if issue == "multiple_rows_required_for_metrics":
                        extra["hint"] = "Use a larger group or report only n for an empty or single-row sample."
                elif issue:
                    extra["normalized_output"] = True
            elif exit_code == 124:
                extra.update(reason_code="workspace_timeout", hint="Reduce the work per call.")
            elif not denied:
                diagnostic = re.search(rb"\nworkspace_error ([A-Za-z]+) ([0-9]{1,6}) ([a-z_]*)\r?\n\Z",
                                       stderr_capture.tail)
                extra["reason_code"] = "workspace_runtime_error"
                if diagnostic:
                    kind = diagnostic[1].decode("ascii")
                    if kind in _RUNTIME_HINTS:
                        extra.update(reason_code=kind, hint=_RUNTIME_HINTS[kind])
                        if self.utc_columns and kind == "IndexError":
                            extra["hint"] += (" For timestamp filters use pd.to_datetime(series, utc=True, "
                                              "errors='coerce'), check missing counts, and compare to UTC bounds.")
                    cause = diagnostic[3].decode("ascii")
                    if kind == "TypeError" and cause in _TYPE_ERROR_HINTS:
                        extra.update(cause=cause, hint=_TYPE_ERROR_HINTS[cause])
                    if 1 <= int(diagnostic[2]) <= len(code.splitlines()):
                        extra["line"] = int(diagnostic[2])
            result = {"exit_code": exit_code, "stdout": metrics or "", "stderr": "", "aggregate_only": True, **extra}
            if denied:
                self._last_static_denial = (code, {k: v for k, v in result.items() if k != "search_rows_consumed"})
            return result
        stdout = self.sanitize(stdout.decode("utf-8", errors="replace").replace("\r\n", "\n"))
        stderr = self.sanitize(stderr.decode("utf-8", errors="replace").replace("\r\n", "\n"))
        overflow = len(stdout) > _OUTPUT_PREVIEW_LIMIT
        capture_truncated = stdout_capture.size > _PIPE_CAPTURE_LIMIT
        if overflow:
            encoded = stdout.encode("utf-8")
            if len(encoded) > _PIPE_CAPTURE_LIMIT:
                stdout = encoded[:_PIPE_CAPTURE_LIMIT].decode("utf-8", errors="ignore")
                capture_truncated = True
            self._resolve("notes/last_eda_output.txt").write_text(stdout, encoding="utf-8", newline="")
        if overflow and capture_truncated:
            extra["overflow_file_truncated"] = True
        return {"exit_code": exit_code, "stdout": stdout[:_OUTPUT_PREVIEW_LIMIT],
                "stderr": stderr[:_OUTPUT_PREVIEW_LIMIT],
                "truncated": overflow or len(stderr) > _OUTPUT_PREVIEW_LIMIT or capture_truncated
                             or stderr_size > _PIPE_CAPTURE_LIMIT,
                "overflow_file": "notes/last_eda_output.txt" if overflow else None,
                "total_output_lines": len(stdout.splitlines()),
                "notes_files": [] if denied else [f["path"] for f in self.list_files()["files"]
                                                   if f["path"].startswith("notes/")],
                **extra}
