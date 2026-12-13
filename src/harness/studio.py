"""Loopback-only Studio. The browser controls a local harness, never a shell."""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from contextlib import suppress

import psutil
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, SecretStr

from . import _dashboard, studio_desktop as desktop
from ._artifact_io import read_json, write_atomic_bytes
from .paths import project_root
from .studio_connection import Connection
from .studio_data import build_config, prepare_data


class Settings(BaseModel):
    provider: str = Field(pattern="^(openai|codex-cli)$")
    model: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$")
    effort: str = Field(default="", pattern="^(|low|medium|high|xhigh)$")
    key: SecretStr = Field(default=SecretStr(""), max_length=1024)
    save: bool = False


class Start(BaseModel):
    draft: str
    name: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=8000)
    options: dict
    research_mode: str = Field(default="guided", pattern="^(guided|team|legacy)$")
    max_tokens: int = Field(ge=10000, le=10000000)
    max_seconds: int = Field(ge=60, le=604800)
    input_price: float | None = Field(default=None, ge=0, le=100000)
    output_price: float | None = Field(default=None, ge=0, le=100000)
    consent: bool


class Reply(BaseModel):
    turn: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=8000)


def _save(path, value):
    write_atomic_bytes(path, json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def _get(path, default):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _checked(base, name):
    if not re.fullmatch("[a-f0-9]{32}", name) or not (base / name).is_dir() or (
        base / name
    ).resolve().parent != base.resolve():
        raise HTTPException(404, "프로젝트를 찾지 못했습니다.")
    return base / name


def _ingest(files: list[UploadFile], temp: Path, *, native=False, prediction=False):
    if prediction and any(not f.size for f in files):
        raise HTTPException(400, "예측할 파일에 데이터가 없습니다.")
    if not prediction and (any(not f.size for f in files) or sum(f.size for f in files) > 70_000_000):
        raise HTTPException(400, "빈 파일은 제외하고 합계 70MB 이하로 선택하세요.")
    sources = []
    for index, file in enumerate(files):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".xlsx", ".csv"}:
            raise HTTPException(400, "CSV 또는 Excel(.xlsx) 파일을 선택하세요.")
        # Client paths are display metadata only, including for duplicate basenames.
        source = temp / f"source-{index}{suffix}"
        with source.open("xb") as target:
            shutil.copyfileobj(file.file, target)
        sources.append(source)
    try:
        return desktop.prepare_selected(sources, temp, desktop=native or prediction)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


def _houses(root, path):
    # Use only physical attributes and convert the benchmark's log target back to dollars.
    fields = ["Id", "OverallQual", "YearBuilt", "GrLivArea", "GarageCars", "TotalBsmtSF"]
    with (
        (root / "benchmarks/datasets/ames_housing_rmsle.csv").open(encoding="utf-8-sig") as f,
        path.open("w", newline="", encoding="utf-8") as out,
    ):
        w = csv.writer(out)
        w.writerow([*fields, "SalePrice"])
        for row in csv.DictReader(f):
            w.writerow([*(row[c] for c in fields), round(math.expm1(float(row["log_sale_price"])))])


def _launch(folder, settings):
    # Credentials travel once by pipe. Never put them on the command line or in a project.
    env = {k: v for k, v in os.environ.items() if k.upper() != "OPENAI_API_KEY"}
    process = subprocess.Popen(
        [sys.executable, "-B", "-X", "utf8", "-m", "harness.studio_worker", str(folder)],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        with process.stdin as pipe:
            pipe.write(json.dumps(settings).encode() + b"\n")
    except OSError:
        process.terminate()
        raise
    return process


def _process(folder):
    ref = _get(folder / "worker.json", {})
    if "pid" in ref:
        with suppress(psutil.Error):
            proc = psutil.Process(ref["pid"])
            if proc.create_time() == ref["born"] and proc.is_running():
                return proc
    return None


def _stop(folder):
    # Let the worker end between requests. A cancelled training job must not keep spending.
    time.sleep(2)
    proc = _process(folder)
    if not proc:
        return
    with suppress(psutil.Error):
        if not any("harness.studio_worker" in p.cmdline() for p in [proc, *proc.children()]):
            return
        tree = [*reversed(proc.children(recursive=True)), proc]
        for child in tree:
            with suppress(psutil.Error):
                child.terminate()
        _, alive = psutil.wait_procs(tree, timeout=3)
        for child in alive:
            with suppress(psutil.Error):
                child.kill()


def _status(folder):
    meta = read_json(folder / "meta.json")
    state = _get(folder / "state.json", {"status": "running", "messages": [], "tokens": 0})
    if state["status"] in ("running", "waiting"):
        if (folder / "cancel").exists():
            state.update(status="cancelled", offer=False)
        elif (folder / "worker.json").exists() and not _process(folder):
            state.update(status="failed", offer=False, error="실행 프로세스가 종료됐습니다. 자료와 설정을 확인하고 다시 시작하세요.")
        elif state["status"] == "waiting" and (folder / f"reply-{state['turn']}.json").exists():
            state.update(status="running", offer=False)
    return meta, state


def _experiments(run, snapshot):
    """Expose comparable Search scores, never generated code or evaluation rows."""
    if "design_run" not in snapshot.get("stages", {}):
        return []
    state = _get(run / "07_design_run/orchestration_state.json", {})
    trials = []
    for index, row in enumerate(state.get("candidates", []), 1):
        search = row.get("search") or {}
        name = search.get("primary_metric")
        value = (search.get("metrics") or {}).get(name)
        if not name or type(value) not in (float, int) or not math.isfinite(value):
            continue
        trials.append({"number": index, "family": row.get("family_id") or "custom",
                       "metric": name, "score": value, "qualified": search.get("search_qualified") is True,
                       "selected": row.get("bundle_id") == state.get("selected_bundle_id")})
    return trials


def _details(folder):
    meta, state = _status(folder)
    run = folder / "run"
    summary = _get(run / "pipeline_summary.json", None)
    snapshot = _dashboard._snapshot(summary, run, state["status"] == "failed") if summary else {}
    report_dir = run / "08_report"
    complete = state["status"] == "completed"
    rendered = snapshot.get("stages", {}).get("customer_report", {}).get("status") == "completed"
    report = (complete or rendered) and (report_dir / "customer_report.html").is_file()
    can_predict = complete and report and (report_dir / "input_template.csv").is_file() and (
        meta.get("large") or snapshot.get("deployment_recommendation") in ("deploy_ml", "deploy_rule")
    )
    results = []
    for path in sorted((folder / "predictions").glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        if re.fullmatch("[a-f0-9]{32}", path.stem):
            results.append({"id": path.stem, "created": path.stat().st_mtime})
    if snapshot.get("stages", {}).get("intake", {}).get("status") == "running":
        snapshot["researching"] = (run / "02_consultation/design_agreement.json").is_file()
    usage = (summary or {}).get("llm_usage", {}).get("total", {})
    cost = None
    if (meta.get("input_price") is not None and meta.get("output_price") is not None
            and usage.get("unknown_usage_calls") == 0 and usage.get("known_tokens") == state.get("tokens")):
        cost = (usage["input_tokens"] * meta["input_price"] + usage["output_tokens"] * meta["output_price"]) / 1e6
    return {**meta, **state, "progress": snapshot, "report": report, "can_predict": can_predict,
            "experiments": _experiments(run, snapshot), "cost": cost, "predictions": results}


def create_app(storage: Path, origin: str, token: str, *, root=None, drops=None):
    root = root or project_root()
    web = root / "web" / "public"
    storage.mkdir(parents=True, exist_ok=True)
    session = secrets.token_urlsafe(32)
    drafts = storage / ".drafts"
    drafts.mkdir(exist_ok=True)
    # Expire abandoned uploads without touching saved projects.
    for path in drafts.glob("*/input.*"):
        if path.suffix not in (".csv", ".parquet"):
            continue
        if path.stat().st_mtime < time.time() - 86400 and re.fullmatch("[a-f0-9]{32}", path.parent.name):
            path.unlink(missing_ok=True)
            (path.parent / "profile.json").unlink(missing_ok=True)
            with suppress(OSError):
                path.parent.rmdir()
    native = os.getenv("AUTOML_DESKTOP") == "1"
    picker = desktop.Picker(drops) if native else None
    conn = Connection(root)
    if native and conn.provider == "codex-cli" and conn.public()["codex"]:
        conn.connect("codex-cli", conn.model, effort=conn.effort)
    lock = threading.Lock()
    children = {}
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    cookie = "studio_" + origin.rsplit(":", 1)[-1]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        path = request.url.path
        if request.headers.get("host") != origin.removeprefix("http://") or (
            request.headers.get("origin", origin) != origin
        ) or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "이 PC에서 실행한 창을 사용하세요."}, 403)
        if path.startswith("/api/"):
            length = request.headers.get("content-length", "")
            if request.method == "POST" and (request.headers.get("x-studio") != "1" or
                                             not length.isdecimal() or len(length) > 19):
                return JSONResponse({"detail": "허용된 파일 크기나 요청 형식을 확인하세요."}, 400)
            if path != "/api/session" and not secrets.compare_digest(request.cookies.get(cookie, ""), session):
                return JSONResponse({"detail": "시작 창의 주소로 다시 열어 주세요."}, 401)
            if request.method == "POST" and int(length) > 71_000_000:
                if not re.fullmatch(r"/api/projects/[a-f0-9]{32}/predict", path):
                    return JSONResponse({"detail": "허용된 파일 크기를 확인하세요."}, 400)
                # Multipart uploads spool to disk before the prediction working copy is created.
                if int(length) > min(shutil.disk_usage(tempfile.gettempdir()).free, shutil.disk_usage(storage).free) // 2:
                    return JSONResponse({"detail": "예측 자료를 준비할 디스크 공간이 부족해요."}, 413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(_, exc):
        return JSONResponse({"detail": "모델 이름이나 입력 값의 길이와 범위를 확인하세요."}, 422)

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    @app.get("/app.js")
    def script():
        return FileResponse(web / "app.js", media_type="text/javascript")

    @app.get("/app.css")
    def style():
        return FileResponse(web / "app.css", media_type="text/css")

    @app.post("/api/session")
    def unlock(request: Request):
        if not secrets.compare_digest(request.headers.get("x-launch", ""), token):
            raise HTTPException(403, "시작 창의 주소로 다시 열어 주세요.")
        response = JSONResponse({"ok": True})
        response.set_cookie(cookie, session, httponly=True, samesite="strict")
        return response

    @app.get("/api/settings")
    def settings():
        return conn.public()

    @app.post("/api/settings")
    def configure(options: Settings):
        try:
            with lock:
                return conn.connect(options.provider, options.model, options.key.get_secret_value(),
                                    options.effort, options.save)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/clear")
    def disconnect():
        try:
            with lock:
                return conn.clear()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    def save_draft(folder, info, names):
        filename = names[0]
        if len(names) > 1:
            filename = f"{Path(filename).stem[:130]} 외 {len(names) - 1}개.csv"
            info["files"] = names
        draft = drafts / uuid.uuid4().hex
        profile = {"id": draft.name, "filename": filename, **info}
        data = "input.parquet" if info.get("large") else "input.csv"
        _save(folder / "profile.json", profile)
        draft.mkdir()
        (folder / data).rename(draft / data)
        (folder / "profile.json").rename(draft / "profile.json")
        return profile

    @app.get("/api/desktop")
    def hardware():
        return desktop.hardware(native)

    @app.post("/api/desktop/pick")
    def pick_files(request: desktop.Pick):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        return picker.pick(request.mode, request.ticket, request.drop_id)

    def import_selection(request, folder):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        sources = picker.resolve(request)
        try:
            paths = desktop.unpack_selected(sources, folder)
            info = desktop.prepare_selected(paths, folder, request.large)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError:
            raise HTTPException(400, "선택 파일과 사용 가능한 디스크 공간을 확인하세요.") from None
        return info, [s.name[:150] for s in sources]

    @app.post("/api/desktop/import")
    def native_upload(request: desktop.Selection):
        with tempfile.TemporaryDirectory(dir=drafts) as tmp:
            folder = Path(tmp)
            info, names = import_selection(request, folder)
            return save_draft(folder, info, names)

    @app.post("/api/upload")
    def upload(file: list[UploadFile] | None = None, demo: bool = False):
        with tempfile.TemporaryDirectory(dir=drafts) as tmp:
            folder = Path(tmp)
            if demo:
                _houses(root, folder / "houses.csv")
                info = prepare_data(folder / "houses.csv", folder / "input.csv")
                names = ["주택 거래 예시.csv"]
            elif file:
                info = _ingest(file, folder, native=native)
                names = [Path(item.filename.replace("\\", "/")).name[:150] for item in file]
            else:
                raise HTTPException(400, "자료를 첨부하세요.")
            return save_draft(folder, info, names)

    @app.post("/api/discard/{ident}")
    def discard(ident: str):
        with lock:
            draft = _checked(drafts, ident)
            (draft / "input.csv").unlink(missing_ok=True)
            (draft / "input.parquet").unlink(missing_ok=True)
            (draft / "profile.json").unlink(missing_ok=True)
            draft.rmdir()
        return {"ok": True}


    @app.get("/api/projects")
    def projects():
        items = []
        for folder in storage.iterdir():
            if not re.fullmatch("[a-f0-9]{32}", folder.name) or not (folder / "meta.json").is_file():
                continue
            with suppress(OSError, KeyError, ValueError):
                meta, state = _status(folder)
                items.append({"id": folder.name, "name": meta["name"], "created": meta["created"],
                              "status": state["status"]})
        return sorted(items, key=lambda r: r["created"], reverse=True)

    @app.post("/api/projects")
    def start(body: Start):
        if not body.consent or not body.message.strip() or not body.name.strip():
            raise HTTPException(400, "분석 목표와 프로젝트 이름을 입력하고 전송 범위를 확인하세요.")
        with lock:
            draft = _checked(drafts, body.draft)
            profile = read_json(draft / "profile.json")
            large = bool(profile.get("large"))
            try:
                if large:
                    from .studio_large import large_config
                    cfg = large_config(profile, body.options)
                    settings = conn.settings() if cfg["advice"] else {"provider": "local", "model": "XGBoost"}
                else:
                    cfg = build_config(profile, body.options)
                    settings = conn.settings()
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            for k in list(children):
                if children[k].poll() is not None:
                    del children[k]
            if any(p["status"] in ("running", "waiting") for p in projects()):
                raise HTTPException(409, "진행 중인 상담이나 연구를 완료하거나 중단한 뒤 시작하세요.")
            folder = storage / body.draft
            folder.mkdir()
            meta = {"id": folder.name, "name": body.name.strip(), "filename": profile["filename"],
                    "message": body.message.strip(), "profile": profile, "config": cfg, "created": time.time(),
                    "research_mode": body.research_mode, "max_tokens": body.max_tokens, "max_seconds": body.max_seconds,
                    "input_price": body.input_price, "output_price": body.output_price,
                    "model": settings["model"], "provider": settings["provider"]}
            meta["large"] = large
            data = "input.parquet" if large else "input.csv"
            (draft / data).rename(folder / data)
            _save(folder / "meta.json", meta)
            (draft / "profile.json").unlink()
            draft.rmdir()
            try:
                process = _launch(folder, settings)
                children[folder.name] = process
                _save(folder / "worker.json", {"pid": process.pid, "born": psutil.Process(process.pid).create_time()})
            except (OSError, psutil.Error):
                if not (folder / "state.json").is_file():
                    _save(folder / "state.json", {"status": "failed", "messages": [], "tokens": 0,
                          "error": "프로그램을 시작하지 못했습니다. 설치 상태와 디스크 공간을 확인하세요."})
            return _details(folder)

    @app.get("/api/projects/{ident}")
    def project(ident: str):
        return _details(_checked(storage, ident))

    @app.get("/api/projects/{ident}/events")
    async def events(ident: str):
        folder = _checked(storage, ident)

        async def watch():
            previous = ""
            while True:
                data = await asyncio.to_thread(_details, folder)
                encoded = json.dumps(data, ensure_ascii=False)
                if previous != encoded:
                    yield f"data: {encoded}\n\n"
                    previous = encoded
                if data["status"] not in ("running", "waiting"):
                    break
                await asyncio.sleep(1)
        return StreamingResponse(watch(), media_type="text/event-stream")

    @app.post("/api/projects/{ident}/reply")
    def reply(ident: str, body: Reply):
        folder = _checked(storage, ident)
        with lock:
            _, state = _status(folder)
            if state["status"] != "waiting" or body.turn != state["turn"] or not body.text.strip():
                raise HTTPException(409, "이미 답한 질문이거나 빈 답변입니다. 최신 질문을 확인하세요.")
            _save(folder / f"reply-{body.turn}.json", {"text": body.text.strip()})
        return {"ok": True}

    @app.post("/api/projects/{ident}/cancel")
    def cancel(ident: str):
        folder = _checked(storage, ident)
        with lock:
            if _status(folder)[1]["status"] in ("running", "waiting"):
                (folder / "cancel").touch()
                threading.Thread(target=_stop, args=(folder,), daemon=True).start()
        return _details(folder)

    @app.post("/api/projects/{ident}/retry")
    def copy_for_retry(ident: str):
        folder = _checked(storage, ident)
        meta, state = _status(folder)
        if state["status"] not in ("failed", "cancelled"):
            raise HTTPException(409, "중단된 의뢰만 다시 준비할 수 있습니다.")
        draft = drafts / uuid.uuid4().hex
        draft.mkdir()
        data = "input.parquet" if meta.get("large") else "input.csv"
        shutil.copyfile(folder / data, draft / data)
        profile = {**meta["profile"], "id": draft.name, "filename": meta["filename"]}
        _save(draft / "profile.json", profile)
        return profile

    @app.get("/api/projects/{ident}/files/{kind}")
    def download(ident: str, kind: str, inline: bool = False):
        folder = _checked(storage, ident)
        detail = _details(folder)
        if not detail["report"]:
            raise HTTPException(404, "보고서가 아직 준비되지 않았습니다.")
        directory = folder / "run/08_report"
        if kind == "report":
            return FileResponse(directory / "customer_report.html", media_type="text/html",
                                filename=None if inline else "분석보고서.html")
        if kind == "markdown":
            return FileResponse(directory / "customer_report.md", filename="분석보고서.md")
        if kind == "template" and detail["can_predict"]:
            return FileResponse(directory / "input_template.csv", filename="입력양식.csv")
        if kind in (item["id"] for item in detail["predictions"]) and detail["can_predict"]:
            return FileResponse(folder / "predictions" / f"{kind}.csv", filename="예측결과.csv")
        raise HTTPException(404, "파일을 찾지 못했습니다.")

    @app.post("/api/projects/{ident}/predict")
    def predict(ident: str, file: UploadFile):
        return run_prediction(ident, file=file)

    @app.post("/api/projects/{ident}/desktop-predict")
    def desktop_predict(ident: str, request: desktop.Selection):
        if not picker:
            raise HTTPException(403, "설치형 앱에서만 사용할 수 있습니다.")
        return run_prediction(ident, selection=request)

    def run_prediction(ident, *, file=None, selection=None):
        folder = _checked(storage, ident)
        if not _details(folder)["can_predict"]:
            raise HTTPException(409, "독립 평가에서 사용이 승인된 프로젝트가 필요합니다.")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp)
            if selection is not None:
                profile, _ = import_selection(selection, temp)
            else:
                profile = _ingest([file], temp, prediction=True)
            data = temp / ("input.parquet" if profile.get("large") else "input.csv")
            with (folder / "run/08_report/input_template.csv").open(encoding="utf-8-sig", newline="") as f:
                expected = set(next(csv.reader(f)))
            columns = set(profile["columns"])
            if expected != columns:
                missing = ", ".join(sorted(expected-columns)[:10])
                extra = ", ".join(sorted(columns-expected)[:10])
                raise HTTPException(400, f"입력 양식과 열이 다릅니다. 빠진 열은 {missing or '없음'}, 추가된 열은 {extra or '없음'}입니다.")
            result = temp / "result.csv"
            try:
                if read_json(folder / "meta.json").get("large"):
                    from .studio_large_model import predict_large
                    summary = {"rows": predict_large(folder / "run/model", data, result)}
                else:
                    from .studio_prediction import predict_new_data
                    summary = predict_new_data(folder / "run", data, result)
                if summary["rows"] != profile["rows"]:
                    raise ValueError("Prediction row count mismatch.")
            except Exception:
                raise HTTPException(400, "값의 형식과 날짜, 중복 ID를 확인하세요. 연구 당시 설치 환경과 승인 기록도 필요합니다.") from None
            name = uuid.uuid4().hex
            out = folder / "predictions"
            out.mkdir(exist_ok=True)
            result.rename(out / f"{name}.csv")
            return {"id": name, "rows": summary["rows"], "actions": summary.get("actions")}

    return app


def main():
    import uvicorn
    if os.getenv("AUTOML_DESKTOP") == "1":
        desktop.configure_desktop()
    root = project_root()
    storage = Path(os.getenv("AUTOML_STUDIO_DIR") or Path.home() / ".harness" / "studio" / "projects").resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        token = secrets.token_urlsafe(32)
        url = f"{origin}/#launch={token}"
        drops = None
        if os.getenv("AUTOML_DESKTOP") == "1" and os.getenv("AUTOML_DESKTOP_PARENT_PID") and sys.stdin:
            drops = desktop.NativeDrops(desktop.drop_messages(sys.stdin.buffer))
        app = create_app(storage, origin, token, root=root, drops=drops)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        if os.getenv("AUTOML_DESKTOP") == "1":
            desktop.watch_parent(server)

        def open_window():
            while not server.started and not server.should_exit:
                time.sleep(.1)
            if server.started:
                print(f"\nAutoML이 준비됐습니다. 이 창을 열어 두세요.\n{url}\n주소를 공유하지 마세요.\n"
                      f"내 프로젝트 폴더  {storage}\n", flush=True)
                if not os.environ.get("AUTOML_NO_BROWSER"):
                    webbrowser.open(url)
        threading.Thread(target=open_window, daemon=True).start()
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
