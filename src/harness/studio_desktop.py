"""Windows desktop file selection. The WebView gets display names and one opaque ticket."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import threading
from typing import Literal

from fastapi import HTTPException
import psutil
from pydantic import BaseModel, Field, StrictInt

from .studio_data import prepare_tables


class Pick(BaseModel):
    mode: Literal["files", "folder"]


class Selection(BaseModel):
    ticket: str = Field(min_length=1, max_length=64)
    indices: list[StrictInt] = Field(min_length=1)
    large: bool = False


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
    if shutil.which(os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex"):
        os.environ.setdefault("AUTOML_PROVIDER", "codex-cli")
        if os.environ["AUTOML_PROVIDER"] == "codex-cli":
            os.environ.setdefault("AUTOML_MODEL", "codex-default")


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


def _dialog(mode):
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
        return list(filedialog.askopenfilenames(parent=root, title="분석할 파일 선택",
                                               filetypes=[("데이터 파일", "*.csv *.xlsx")]))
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


def _paths(mode, selected):
    if mode == "files":
        for name in selected:
            yield Path(name), ""
    elif selected:
        base = Path(selected[0])
        def unreadable(error):
            raise error
        for folder, dirs, names in os.walk(base, onerror=unreadable):
            here = Path(folder)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and _regular(here / d))
            for name in sorted(names):
                yield here / name, here.relative_to(base.parent).as_posix()


class Picker:
    def __init__(self):
        self.ticket = ""
        self.items = []
        self.lock = threading.Lock()

    def pick(self, mode):
        with self.lock:
            items, entries = [], []
            try:
                for path, folder in _paths(mode, _choose(mode)):
                    if path.suffix.lower() not in {".csv", ".xlsx"} or path.name.startswith((".", "~$")):
                        continue
                    if not path.is_file() or not _regular(path):
                        continue
                    stat = path.stat()
                    items.append((path, stat.st_size, stat.st_mtime_ns))
                    entries.append(dict(name=path.name, folder=folder, size=stat.st_size))
            except OSError:
                raise HTTPException(400, "폴더나 파일을 읽을 권한과 로컬 저장 상태를 확인하세요.") from None
            self.items = items
            self.ticket = secrets.token_hex(24) if items else ""
            return dict(ticket=self.ticket, entries=entries)

    def resolve(self, selection):
        with self.lock:
            indices = selection.indices
            if (not self.ticket or selection.ticket != self.ticket or len(indices) != len(set(indices))
                    or any(i < 0 or i >= len(self.items) for i in indices)):
                raise HTTPException(400, "파일 목록이 바뀌었습니다. 다시 선택하세요.")
            paths = []
            try:
                for i in indices:
                    path, size, modified = self.items[i]
                    info = path.stat()
                    if (info.st_size, info.st_mtime_ns) != (size, modified) or not _regular(path):
                        raise OSError
                    paths.append(path)
            except OSError:
                raise HTTPException(400, "파일이 바뀌었거나 접근할 수 없어요. 다시 선택하세요.") from None
            return paths


def prepare_selected(paths, folder, large=False, desktop=True):
    """Only CSV takes the disk-backed path. Keep existing contracts for small tables."""
    csv_only = all(path.suffix.lower() == ".csv" for path in paths)
    total = sum(path.stat().st_size for path in paths)
    if not csv_only and (large or total > 70_000_000):
        raise ValueError("큰 엑셀 파일은 UTF-8 CSV로 저장한 뒤 다시 선택하세요.")
    if not desktop or not (large or total > 70_000_000):
        try:
            profile = prepare_tables(paths, folder / "input.csv")
        except ValueError as exc:
            if not desktop or not csv_only or "70MB" not in str(exc):
                raise
        else:
            if not desktop or profile["rows"] <= 500_000:
                return profile
            if not csv_only:
                raise ValueError("50만 행을 넘는 엑셀 자료는 UTF-8 CSV로 저장한 뒤 다시 선택하세요.")
    from .studio_parquet import prepare_parquet
    profile = prepare_parquet(paths, folder / "input.parquet")
    return dict(profile, large=True)


if __name__ == "__main__":
    print(json.dumps(_dialog(sys.argv[1])))
