"""Windows desktop file selection. The WebView gets display names and one opaque ticket."""
from __future__ import annotations

import csv
from contextlib import ExitStack
import gzip
import json
from lzma import LZMAError
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from time import monotonic
import time
from typing import Literal, NamedTuple
from zipfile import BadZipFile, ZipFile, ZipInfo
import zlib

from fastapi import HTTPException
import psutil
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from . import studio_data
from ._artifact_io import ArtifactIntegrityError, require_plain
from ._resources import plan_resources
from .studio_native_parquet import ApprovedParquet, selected_file_identity
from .studio_progress import current_upload, watch_rows


SUPPORTED_TABLES = (".csv", ".xlsx", ".tsv", ".csv.gz", ".parquet", ".json", ".jsonl")


class Pick(BaseModel):
    mode: Literal["files", "folder", "drop", "inspect_parquet"]
    ticket: str = Field(default="", max_length=64)
    drop_id: str = Field(default="", max_length=64)


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket: str = Field(min_length=1, max_length=64)
    indices: list[StrictInt] = Field(min_length=1)


def _command(args, timeout=8):
    result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            timeout=timeout, check=True)
    return result.stdout.strip()


def configure_desktop():
    """Use the installed app's CLI when available, without persisting credentials."""
    if not os.getenv("CODEX_APP_RUNTIME_CLI_PATH") and sys.platform == "win32":
        shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        try:
            location = _command([str(shell), "-NoProfile", "-NonInteractive", "-Command",
                                 "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
                                 "(Get-AppxPackage OpenAI.Codex | Select-Object -First 1).InstallLocation"])
            cli = Path(location.lstrip("\ufeff")) / "app/resources/codex.exe"
            if location and cli.is_absolute() and cli.is_file():
                os.environ["CODEX_APP_RUNTIME_CLI_PATH"] = str(cli)
        except (OSError, subprocess.SubprocessError):
            pass
    if os.getenv("AUTOML_DESKTOP") == "1" and shutil.which(os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex"):
        os.environ.setdefault("AUTOML_PROVIDER", "codex-cli")


def watch_parent(server):
    parent = os.getenv("AUTOML_DESKTOP_PARENT_PID")
    if parent and parent.isdecimal():
        def monitor():
            try:
                psutil.Process(int(parent)).wait()
            except psutil.Error:
                pass
            server.should_exit = True
        threading.Thread(target=monitor, daemon=True).start()


def hardware(enabled):
    gpu = None
    if enabled and shutil.which("nvidia-smi"):
        try:
            gpu = _command(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], 4).splitlines()[0]
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    return dict(enabled=enabled, cpu_threads=os.cpu_count() or 1,
                ram_gb=round(psutil.virtual_memory().total / 1024**3, 1), gpu=gpu)


def _windows_folders():
    """Tk supports only one folder. Use the Windows IFileOpenDialog directly."""
    from ctypes import (HRESULT, POINTER, WINFUNCTYPE, byref, c_uint, c_void_p, c_wchar_p,
                        oledll, windll)
    from uuid import UUID

    # COM method indices follow IFileOpenDialog, IShellItemArray and IShellItem in ShObjIdl_core.h.
    release = WINFUNCTYPE(c_uint)(2, "Release")
    clsid = UUID("dc1c5a9c-e88a-4dde-a5a1-60f82a20aef7").bytes_le
    iid = UUID("d57c7288-d4ad-4768-be02-9d969532d960").bytes_le
    with ExitStack() as cleanup:
        oledll.ole32.CoInitializeEx(None, 2)  # COINIT_APARTMENTTHREADED
        cleanup.callback(windll.ole32.CoUninitialize)
        dialog = c_void_p()
        oledll.ole32.CoCreateInstance(clsid, None, 1, iid, byref(dialog))
        cleanup.callback(release, dialog)
        options = c_uint()
        WINFUNCTYPE(HRESULT, POINTER(c_uint))(10, "GetOptions")(dialog, byref(options))
        # FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_ALLOWMULTISELECT | FOS_DONTADDTORECENT
        flags = options.value | 0x20 | 0x40 | 0x200 | 0x2000000
        WINFUNCTYPE(HRESULT, c_uint)(9, "SetOptions")(dialog, flags)
        WINFUNCTYPE(HRESULT, c_wchar_p)(17, "SetTitle")(dialog, "분석할 폴더 선택 (Ctrl 또는 Shift로 여러 개 선택)")
        # A hidden Tk owner hides the picker from the taskbar and accessibility tools.
        result = WINFUNCTYPE(c_uint, c_void_p)(3, "Show")(dialog, None)
        if result == 0x800704C7:  # HRESULT_FROM_WIN32(ERROR_CANCELLED)
            return []
        if result:
            raise OSError(result, "IFileOpenDialog.Show")

        items, count = c_void_p(), c_uint()
        WINFUNCTYPE(HRESULT, POINTER(c_void_p))(27, "GetResults")(dialog, byref(items))
        cleanup.callback(release, items)
        WINFUNCTYPE(HRESULT, POINTER(c_uint))(7, "GetCount")(items, byref(count))
        paths = []
        for index in range(count.value):
            item, path = c_void_p(), c_wchar_p()
            WINFUNCTYPE(HRESULT, c_uint, POINTER(c_void_p))(8, "GetItemAt")(items, index, byref(item))
            try:
                # SIGDN_FILESYSPATH returns an allocated UTF-16 string.
                WINFUNCTYPE(HRESULT, c_uint, POINTER(c_wchar_p))(5, "GetDisplayName")(item, 0x80058000, byref(path))
                paths.append(path.value)
            finally:
                windll.ole32.CoTaskMemFree(path)
                release(item)
        return paths


def _dialog(mode):
    if mode == "folder" and sys.platform == "win32":
        return _windows_folders()
    # Tk owns its process's main thread, never a FastAPI worker thread.
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if mode == "folder":
            folder = filedialog.askdirectory(parent=root, title="분석할 폴더 선택", mustexist=True)
            return [folder] if folder else []
        if mode == "inspect_parquet":
            path = filedialog.askopenfilename(parent=root, title="크기·형식만 확인할 Parquet 파일 한 개 선택 (상담·연구 없음)",
                                              filetypes=[("Parquet 파일", "*.parquet")])
            return [path] if path else []
        patterns = " ".join("*" + ext for ext in (*SUPPORTED_TABLES, ".zip"))
        return list(filedialog.askopenfilenames(parent=root, title="분석할 파일 선택",
                                               filetypes=[("데이터 파일", patterns)]))
    finally:
        root.destroy()


def _choose(mode):
    try:
        return json.loads(_command([sys.executable, "-I", "-X", "utf8", "-m",
                                    "harness.studio_desktop", mode], timeout=None))
    except (OSError, ValueError, subprocess.SubprocessError):
        raise HTTPException(400, "파일 선택 창을 열 수 없습니다. 앱을 다시 실행해 주세요.") from None


def _regular(path):
    return not (path.is_symlink() or getattr(path.stat(), "st_file_attributes", 0) & 0x400)


def drop_messages(pipe):
    """Avoid a blocking Windows stdin read while NumPy loads and inspects standard handles."""
    if sys.platform != "win32":
        yield from pipe
        return
    import _winapi
    import msvcrt

    handle = msvcrt.get_osfhandle(pipe.fileno())
    pending = bytearray()
    while True:
        try:
            available, _ = _winapi.PeekNamedPipe(handle, 0)
            if not available:
                time.sleep(.1)
                continue
            block = pipe.read1(min(available, 65536))
        except OSError:
            return
        if not block:
            return
        pending.extend(block)
        while (end := pending.find(b"\n")) >= 0:
            yield bytes(pending[:end])
            del pending[:end + 1]


class NativeDrops:
    """Only the parent application's private pipe supplies paths. The WebView gets a single-use id."""

    def __init__(self, pipe):
        self.pending = {}
        self.ready = threading.Condition()
        threading.Thread(target=self._read, args=(pipe,), daemon=True).start()

    def _read(self, pipe):
        for line in pipe:
            try:
                event = json.loads(line)
                key, paths = event["id"], event["paths"]
                if not (isinstance(key, str) and key and isinstance(paths, list) and paths
                        and all(isinstance(p, str) and Path(p).is_absolute() for p in paths)):
                    continue
            except (ValueError, TypeError, KeyError):
                continue
            with self.ready:
                # The native event can arrive just before or after its matching WebView request.
                if len(self.pending) >= 8:
                    self.pending.pop(next(iter(self.pending)))
                self.pending[key] = (time.monotonic(), paths)
                self.ready.notify_all()

    def take(self, key):
        with self.ready:
            if self.ready.wait_for(lambda: key in self.pending, timeout=1):
                stamp, paths = self.pending.pop(key)
                if time.monotonic() - stamp <= 30:
                    return paths
        raise HTTPException(400, "놓은 파일을 확인하지 못했어요. 다시 끌어 놓거나 첨부 버튼을 이용하세요.")


def _paths(mode, selected, root_names=None):
    if mode == "files":
        for name in selected:
            yield Path(name), ""
        return

    def unreadable(error):
        raise error

    roots = dict.fromkeys(map(Path, selected))
    if mode == "drop":
        roots = {p: None for p in roots if p.is_dir() and _regular(p)}
        for path in map(Path, selected):
            if path.is_file() and not any(parent in roots for parent in path.parents):
                yield path, ""
    if root_names is None:
        root_names = {}
    labels = {name.casefold() for name in root_names.values()}
    for base in roots:
        if any(parent in roots for parent in base.parents):
            continue
        # Distinguish identically named roots without exposing their parent directories.
        if base not in root_names:
            name = label = base.name or "최상위 폴더"
            number = 1
            while label.casefold() in labels:
                number += 1
                label = f"{name} ({number})"
            root_names[base] = label
            labels.add(label.casefold())
        for folder, dirs, names in os.walk(base, onerror=unreadable):
            here = Path(folder)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and _regular(here / d))
            display = (Path(root_names[base]) / here.relative_to(base)).as_posix()
            for name in sorted(names):
                yield here / name, display


class _Packed(NamedTuple):
    archive: Path
    info: ZipInfo
    name: str


def _zip_tables(path, folder):
    """Read the central directory only. Archive names are display metadata."""
    ignored = stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    try:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                parts = entry.orig_filename.replace("\\", "/").split("/")
                if (not parts[-1].lower().endswith(SUPPORTED_TABLES)
                        or any(not part or part.startswith((".", "~$")) or part == "__MACOSX"
                               or ":" in part or "\x00" in part for part in parts)
                        or entry.flag_bits & 1 or entry.external_attr & ignored
                        or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)):
                    continue
                display = "/".join(filter(None, (folder, path.name, *parts[:-1])))
                yield _Packed(path, entry, parts[-1]), display
    except (BadZipFile, ValueError, EOFError):
        raise HTTPException(400, "ZIP 파일을 읽을 수 없어요. 압축 파일을 확인해 주세요.") from None


def _read_work(name, size):
    # Additional formats are staged as CSV. JSON also scans for late column names.
    suffix = Path(name).suffix.lower()
    passes = 1 if suffix in {".csv", ".xlsx"} else 3 if suffix in {".json", ".jsonl"} else 2
    return size * passes


def unpack_selected(sources, folder):
    """Extract only approved members, in selection order, under generated names."""
    required = sum(s.info.file_size for s in sources if isinstance(s, _Packed))
    if required and required > shutil.disk_usage(folder).free:
        raise ValueError("선택한 ZIP 자료를 풀 디스크 공간이 부족해요.")
    progress = current_upload.get()
    if progress and required:
        progress.total = required + sum(_read_work(s.name, s.info.file_size if isinstance(s, _Packed)
                                                  else s.stat().st_size) for s in sources)
    paths, archives = [], {}
    with ExitStack() as stack:
        for index, source in enumerate(sources):
            if not isinstance(source, _Packed):
                paths.append(source)
                continue
            suffix = next(ext for ext in SUPPORTED_TABLES if source.name.lower().endswith(ext))
            dest = folder / f"packed-{index}{suffix}"
            try:
                if source.archive not in archives:
                    archives[source.archive] = stack.enter_context(ZipFile(source.archive))
                with archives[source.archive].open(source.info) as stream, dest.open("xb") as out:
                    if progress:
                        progress.size = source.info.file_size
                    while chunk := stream.read(1024 * 1024):
                        out.write(chunk)
                        if progress and progress.size:
                            progress.update(out.tell() / progress.size)
                if dest.stat().st_size != source.info.file_size:
                    raise BadZipFile
                if progress:
                    progress.advance()
            except (BadZipFile, ValueError, RuntimeError, EOFError, LZMAError, zlib.error):
                raise ValueError("선택한 ZIP 자료를 풀 수 없어요. 압축 형식과 파일 상태를 확인하세요.") from None
            paths.append(dest)
    return paths


class Picker:
    def __init__(self, drops=None):
        self.drops = drops
        self.ticket = ""
        self.items = []
        self.root_names = {}
        self.inspection_ticket = None
        self.lock = threading.Lock()

    def pick(self, mode, ticket="", drop_id=""):
        with self.lock:
            if mode == "inspect_parquet":
                if ticket or drop_id:
                    raise HTTPException(400, "Parquet 확인 전용 창에서 파일 하나를 새로 선택하세요.")
                return self._pick_inspection()
            if ticket and (mode not in ("folder", "drop") or ticket != self.ticket):
                raise HTTPException(400, "파일 목록이 바뀌었습니다. 다시 선택하세요.")
            items = self.items.copy() if ticket else []
            root_names = self.root_names.copy() if ticket else {}
            seen = {source.archive if isinstance(source, _Packed) else source for source, *_ in items}
            if mode == "drop":
                if not drop_id or self.drops is None:
                    raise HTTPException(400, "파일을 다시 끌어 놓거나 첨부 버튼을 이용하세요.")
                selected = self.drops.take(drop_id)
            else:
                selected = _choose(mode)
            try:
                for path, folder in _paths(mode, selected, root_names):
                    if not path.name.lower().endswith((*SUPPORTED_TABLES, ".zip")) or path.name.startswith((".", "~$")):
                        continue
                    if path in seen or not path.is_file() or not _regular(path):
                        continue
                    meta = path.stat()
                    seen.add(path)
                    if path.suffix.lower() == ".zip":
                        for member, display in _zip_tables(path, folder):
                            items.append((member, meta.st_size, meta.st_mtime_ns, display))
                    else:
                        items.append((path, meta.st_size, meta.st_mtime_ns, folder))
            except OSError:
                raise HTTPException(400, "폴더나 파일을 읽을 권한과 로컬 저장 상태를 확인하세요.") from None
            if selected and not items:
                raise HTTPException(400, "읽을 수 있는 표가 없어요. 파일 형식과 ZIP의 암호 설정을 확인하세요.")
            if not ticket or len(items) != len(self.items):
                self.items = items
                self.root_names = root_names
                self.ticket = secrets.token_hex(24) if items else ""
            entries = [dict(name=source.name, folder=folder,
                            size=source.info.file_size if isinstance(source, _Packed) else size)
                       for source, size, _, folder in items]
            return dict(ticket=self.ticket, entries=entries)

    def _pick_inspection(self):
        self.inspection_ticket = None
        paths = _choose("inspect_parquet")
        if not paths:
            return {"ticket": "", "entries": []}
        if len(paths) != 1 or (path := Path(paths[0])).suffix.lower() != ".parquet":
            raise HTTPException(400, "확인 전용으로 압축하지 않은 로컬 Parquet 파일 하나를 선택하세요.")
        try:
            source = ApprovedParquet(path, selected_file_identity(path))
        except (OSError, ArtifactIntegrityError, studio_data._DataError):
            raise HTTPException(400, "선택한 로컬 Parquet에 접근할 수 없어요. 파일을 다시 선택하세요.") from None
        ticket = secrets.token_hex(24)
        self.inspection_ticket = (ticket, monotonic() + 300, source)
        return {"ticket": ticket, "entries": [{"name": path.name, "size": source.identity[2], "folder": ""}]}

    def resolve(self, selection, *, allow_inspection=False):
        with self.lock:
            indices = selection.indices
            pending = self.inspection_ticket
            if pending and selection.ticket == pending[0]:
                _, expires, source = pending
                if not allow_inspection:
                    raise HTTPException(400, "이 선택은 크기·형식 확인 전용이라 예측에 사용할 수 없어요.")
                self.inspection_ticket = None
                if indices != [0] or monotonic() >= expires:
                    raise HTTPException(400, "확인 전용 파일 선택이 만료됐거나 바뀌었어요. 파일을 다시 선택하세요.")
                try:
                    if selected_file_identity(source.path) != source.identity:
                        raise OSError
                except (OSError, ArtifactIntegrityError, studio_data._DataError):
                    raise HTTPException(400, "파일이 바뀌었거나 접근할 수 없어요. 다시 선택하세요.") from None
                return [source]
            if (not self.ticket or selection.ticket != self.ticket or len(indices) != len(set(indices))
                    or any(i < 0 or i >= len(self.items) for i in indices)):
                raise HTTPException(400, "파일 목록이 바뀌었습니다. 다시 선택하세요.")
            paths = []
            try:
                for i in indices:
                    source, size, modified, _ = self.items[i]
                    path = source.archive if isinstance(source, _Packed) else source
                    info = path.stat()
                    if (info.st_size, info.st_mtime_ns) != (size, modified) or not _regular(path):
                        raise OSError
                    paths.append(source)
            except OSError:
                raise HTTPException(400, "파일이 바뀌었거나 접근할 수 없어요. 다시 선택하세요.") from None
            return paths


def _stage_table(path, dest):
    """Convert extra desktop formats in the private import directory, one record or block at a time."""
    name = path.name.lower()
    if name.endswith((".csv", ".xlsx")):
        return path
    if not name.endswith(SUPPORTED_TABLES) or path.anchor.startswith(("\\\\", "//")):
        raise ValueError("지원하는 형식의 로컬 표 파일을 선택하세요.")
    progress = current_upload.get()
    try:
        require_plain(path)
        if not path.is_file():
            raise ValueError("일반 파일을 선택하세요.")
        if name.endswith(".csv.gz"):
            with path.open("rb") as raw, gzip.GzipFile(fileobj=raw, mode="rb") as source, dest.open("xb") as output:
                remaining = shutil.disk_usage(dest.parent).free
                while chunk := source.read(1024 * 1024):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("CSV 압축을 풀 디스크 공간이 부족해요.")
                    output.write(chunk)
                    if progress:
                        progress.update(raw.tell() / progress.size)
        elif name.endswith(".tsv"):
            with path.open(encoding="utf-8-sig", newline="") as source, dest.open(
                "x", encoding="utf-8", newline=""
            ) as output:
                rows = csv.reader(source, delimiter="\t", strict=True)
                csv.writer(output).writerows(watch_rows(rows, source.buffer))
        else:
            from .studio_columnar import stage_columnar
            stage_columnar(path, dest)
        if progress:
            progress.advance()
    except (EOFError, gzip.BadGzipFile, zlib.error):
        raise ValueError("CSV.GZ 압축을 풀지 못했어요. 파일이 손상되지 않았는지 확인하세요.") from None
    except (csv.Error, UnicodeError):
        raise ValueError("TSV의 UTF-8 인코딩과 탭 구분 기호를 확인하세요.") from None
    except ArtifactIntegrityError:
        raise ValueError("바로 가기 대신 원본 파일을 선택하세요.") from None
    return dest


def input_name(profile):
    # Pre-upgrade drafts used "large" to signal Parquet. Never use it to pick a model.
    return "input.parquet" if profile.get("storage") == "parquet" or profile.get("large") else "input.csv"


def source_name(index, table):
    return f"{index}{Path(input_name(table)).suffix}"


def inspect_selected(source, folder):
    """Only a fresh capability issued by the inspection picker may reach this path."""
    from . import studio_native_parquet as native

    with native.inspection() as deadline, native.open_approved(source, deadline) as (handle, size):
        meta = native.inspect_metadata(source, handle, size, deadline)
        return native.copy_for_inspection(source, handle, size, meta, folder, deadline)


def prepare_upload(paths, folder, *, desktop=True):
    """Preserve each table independently until the consultation establishes its role."""
    if not paths:
        raise ValueError("자료를 첨부하세요.")
    progress = current_upload.get()
    if progress:
        sizes = [path.stat().st_size for path in paths]
        work = sum(_read_work(path.name, size) for path, size in zip(paths, sizes))
        progress.total = max(1, progress.completed + work)
    sources = folder / "sources"
    if len(paths) > 1:
        sources.mkdir()
    tables = []
    for index, path in enumerate(paths):
        if progress:
            progress.size = sizes[index]
        table = prepare_selected([path], folder, desktop=desktop)
        if progress:
            progress.advance()
        if len(paths) == 1:
            return table
        (folder / input_name(table)).rename(sources / source_name(index, table))
        tables.append(table)
    return dict(tables=tables, rows=sum(t["rows"] for t in tables), columns=[], dates=[], ids=[], warnings=[])


def prepare_selected(paths, folder, *, desktop=True, join_keys=None):
    """Choose a storage format only. Both formats go through the same research pipeline."""
    if not desktop and all(path.suffix.lower() in {".csv", ".xlsx"} for path in paths):
        return _prepare_tables(paths, folder, desktop=False, join_keys=join_keys)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        # Studio may already have normalized a web upload to disk-backed Parquet.
        # An automatic combination still has to meet the web size boundaries.
        sources = [_stage_table(path, Path(tmp) / f"source-{i}.csv") for i, path in enumerate(paths)]
        return _prepare_tables(sources, folder, desktop=desktop, join_keys=join_keys)


def _prepare_tables(paths, folder, *, desktop, join_keys=None):
    normalized = folder / "input.csv"
    converted = None
    size = sum(path.stat().st_size for path in paths)
    if not desktop or (size <= studio_data._MAX_BYTES and not plan_resources(0, 0, size_bytes=size).use_disk):
        try:
            converted = studio_data.prepare_tables(paths, normalized, join_keys=join_keys)
        except studio_data._SizeLimit:
            if not desktop:
                raise
        else:
            plan = plan_resources(converted["rows"], len(converted["columns"]), size_bytes=normalized.stat().st_size)
            if not plan.use_disk:
                return converted
            # Reuse the checked table instead of decoding and combining the files twice.
            paths = [normalized]
            join_keys = None
    from .studio_parquet import prepare_parquet
    profile = prepare_parquet(paths, folder / "input.parquet", join_keys=join_keys)
    if converted is not None:
        profile["warnings"][:0] = converted["warnings"]
        normalized.unlink()
    return dict(profile, storage="parquet")


if __name__ == "__main__":
    print(json.dumps(_dialog(sys.argv[1])))
