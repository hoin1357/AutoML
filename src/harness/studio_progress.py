"""Request-local import progress. Only a percentage is visible to the browser."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import re
import threading

from fastapi import HTTPException


current_upload = ContextVar("current_upload", default=None)


class _Progress:
    def __init__(self):
        self.percent = 0
        self.total = 1
        self.completed = 0
        self.size = 1
        self.query = None
        self.lock = threading.Lock()

    def update(self, fraction):
        # Weight files by source size. A disk fallback may reread the same input.
        position = self.completed + self.size * min(1, fraction)
        self.percent = max(self.percent, min(99, int(100 * position / self.total)))

    def advance(self):
        self.update(1)
        self.completed += self.size

    def read(self):
        with self.lock:
            if self.query:
                self.update(self.query() / 100)
            return self.percent


def watch_rows(rows, stream, size=None):
    """Sample the underlying input position without buffering another copy."""
    progress = current_upload.get()
    if not progress:
        yield from rows
        return
    for index, row in enumerate(rows, 1):
        if index % 1024 == 0:
            progress.update(stream.tell() / (size or progress.size))
        yield row


@contextmanager
def watch_copy(db):
    """DuckDB exposes COPY progress while the request thread waits for it."""
    progress = current_upload.get()
    if not progress:
        yield
        return
    db.execute("SET enable_progress_bar = true; SET enable_progress_bar_print = false; SET progress_bar_time = 0")
    with progress.lock:
        progress.query = db.query_progress
    try:
        yield
    finally:
        # Let a concurrent poll finish before the connection closes.
        with progress.lock:
            progress.query = None


class Uploads:
    def __init__(self):
        self._active = {}
        self._finished = deque(maxlen=64)
        self._lock = threading.Lock()

    def percent(self, key):
        with self._lock:
            progress = self._active.get(key)
            if not progress:
                return 100 if key in self._finished else 0
        return progress.read()

    @contextmanager
    def track(self, key):
        if key is None:
            yield
            return
        if not re.fullmatch("[a-f0-9]{32}", key):
            raise HTTPException(400, "파일 불러오기 요청을 확인하세요.")
        with self._lock:
            if key in self._active or key in self._finished:
                raise HTTPException(409, "이미 사용한 파일 불러오기 요청입니다.")
            self._active[key] = progress = _Progress()
        token = current_upload.set(progress)
        saved = False
        try:
            yield
            saved = True
        finally:
            current_upload.reset(token)
            with self._lock:
                del self._active[key]
                if saved:
                    self._finished.append(key)
