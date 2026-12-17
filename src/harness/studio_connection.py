"""One local Studio session. Only the worker receives the private settings."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import RLock, Timer
import tomllib

from ._artifact_io import json_bytes, read_artifact_bytes, write_atomic_bytes
from .broker.codex_transport import CODEX_EFFORTS
from .setup import _local_settings, verify_openai


_EFFORTS = {"", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}
_NON_CHAT = re.compile(
    r"(?:^|[-:.])(?:audio|embedding|image|moderation|realtime|transcribe|tts|whisper|sora|dall-e|"
    r"search-preview|search-api|deep-research|computer-use|instruct|davinci|babbage)(?:[-:.]|$)", re.I,
)


def _model_valid(model):
    return (isinstance(model, str) and not model.lower().startswith("sk-")
            and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)))


def _codex_available():
    return bool(shutil.which(os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex"))


def _codex_catalog():
    """Ask the installed CLI for its picker. Do not start a thread or a model turn."""
    exe = shutil.which(os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex")
    if not exe:
        raise ValueError("Codex CLI가 없습니다. Codex를 설치하거나 OpenAI API를 선택해 주세요.")
    command = [exe, "app-server", "--stdio", "--disable", "hooks", "--disable", "plugins", "--disable", "apps"]
    env = {k: v for k, v in os.environ.items() if k.upper() != "OPENAI_API_KEY"}
    with TemporaryDirectory(prefix="studio-models-") as cwd, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        encoding="utf-8", cwd=cwd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        def send(message):
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()

        def request(method, number, params):
            send({"method": method, "id": number, "params": params})
            for line in proc.stdout:
                response = json.loads(line)
                if response.get("id") == number:
                    return response["result"]
            raise OSError("Incomplete Codex response")

        # EOF on stdin closes the app-server before asynchronous model/list replies.
        timer = Timer(12, proc.kill)
        timer.start()
        try:
            request("initialize", 1, {"clientInfo": {"name": "automl_studio", "version": "4.0.0"}})
            send({"method": "initialized"})
            entries, params = [], {"includeHidden": False, "limit": 200}
            for number in range(2, 12):
                page = request("model/list", number, params)
                entries.extend(page["data"])
                if not page.get("nextCursor"):
                    return entries
                params["cursor"] = page["nextCursor"]
            raise ValueError("Too many Codex model pages")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()


def _codex_defaults(override=None):
    """Read just the model choices. Never load Codex hooks, tools, providers or instructions."""
    config = {}
    try:
        home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()
        if home.is_absolute() and not home.anchor.startswith(("\\\\", "//")):
            raw = read_artifact_bytes(home / "config.toml", limit=1_048_576)
            config = tomllib.loads(raw.decode("utf-8-sig"))
            profiles, selected = config.get("profiles"), config.get("profile")
            if isinstance(profiles, dict) and isinstance(selected, str) and isinstance(profiles.get(selected), dict):
                config = {**config, **profiles[selected]}
    except (OSError, ValueError, RuntimeError):
        pass  # Omit both CLI overrides if no usable local settings were found.
    model = override or config.get("model")
    effort = config.get("model_reasoning_effort")
    return (model if _model_valid(model) else "codex-default",
            effort if isinstance(effort, str) and effort in CODEX_EFFORTS else "")


def _vault():
    # Pin the OS backend. Never fall back to a third-party or plaintext keyring.
    from keyring.backends.Windows import WinVaultKeyring

    return WinVaultKeyring()


def _openai_error(code):
    return ValueError({
        "SDK_MISSING": "OpenAI 연결 모듈이 없습니다. AutoML 시작 파일로 다시 실행해 주세요.",
        401: "API 키를 확인해 주세요. OpenAI에서 인증되지 않았습니다.",
        403: "이 키에 모델 조회 권한이 없습니다. 프로젝트 권한을 확인해 주세요.",
        404: "모델 이름 또는 이 프로젝트에서 사용할 수 있는 모델을 확인해 주세요.",
        429: "OpenAI 요청 한도에 도달했습니다. 사용량과 잔액을 확인해 주세요.",
    }.get(code, "OpenAI에 연결할 수 없습니다. 인터넷 연결을 확인하고 다시 시도해 주세요."))


def _verify(root, model, key):
    if not key:
        raise ValueError("OpenAI API 키를 입력해 주세요.")
    check = verify_openai(root, model, key=key)
    if check["status"] != "VERIFIED_MODEL_ACCESS":
        raise _openai_error(check.get("http_status", check["status"]))


def _api_models(key):
    if not key:
        raise ValueError("OpenAI API 키를 입력해 주세요.")
    try:
        from openai import OpenAI
        with OpenAI(api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=15) as client:
            # The list API reports model ids, not structured-output or effort support.
            ids = {m.id for m in client.models.list().data
                   if _model_valid(m.id) and key != m.id and not _NON_CHAT.search(m.id)}
    except ImportError:
        raise _openai_error("SDK_MISSING") from None
    except Exception as exc:
        raise _openai_error(getattr(exc, "status_code", None)) from None
    if not ids:
        raise ValueError("이 API 키에서 조회할 수 있는 대화 모델이 없습니다.")
    return [dict(id=model, name=model, efforts=[]) for model in sorted(ids, reverse=True)]


class Connection:
    def __init__(self, root: Path):
        self._root = Path(root).resolve()
        self._lock = RLock()
        self._prefs = self._root / "var" / "studio" / "connection.json"
        scope = sha256(os.path.normcase(str(self._root)).encode()).hexdigest()[:24]
        self._service = f"AutoML-Studio-{scope}"
        defaults = {**_local_settings(self._root), **os.environ}
        self.provider = "codex-cli" if defaults.get("AUTOML_PROVIDER") == "codex-cli" else "openai"
        model = defaults.get("AUTOML_MODEL")
        if not _model_valid(model) or model == "codex-default":
            model = None
        self._codex_override = model if self.provider == "codex-cli" else None
        self._codex_selection = "codex-default"
        self._codex_effort_selection = ""
        self._catalog = {}
        self._recommended = "codex-default"
        self.api_model = model if model and self.provider == "openai" else ""
        self.api_effort = ""
        self.ready = self.saved = False
        self.note = ""
        self._key = (defaults.get("OPENAI_API_KEY") or "").strip()
        if self._prefs.is_file():
            try:
                prefs = json.loads(self._prefs.read_bytes())
                key = _vault().get_password(self._service, "openai")
                if key:
                    self._key, self.saved, self.provider = key, True, "openai"
                if _model_valid(prefs["model"]) and prefs["effort"] in _EFFORTS:
                    self.api_model, self.api_effort = prefs["model"], prefs["effort"]
            except Exception:
                self.note = "저장된 연결을 읽지 못했습니다. API 키와 모델을 다시 확인해 주세요."

    def _codex_choice(self, *, automatic=False):
        model, effort = _codex_defaults(self._codex_override)
        if not automatic and self._codex_selection != "codex-default":
            model = self._codex_selection
        elif self._catalog and model not in self._catalog:
            model = self._recommended
        if not automatic and self._codex_effort_selection:
            return model, self._codex_effort_selection
        if model in self._catalog and effort and effort not in self._catalog[model]["efforts"]:
            effort = self._catalog[model]["default_effort"]
        return model, effort

    def models(self, provider, key=""):
        """Discover models without changing the connection or storing a typed key."""
        if provider == "openai":
            with self._lock:
                key, current = key.strip() or self._key, self.api_model
            models = _api_models(key)
            default = current if any(item["id"] == current for item in models) else ""
            return dict(models=models, default=default, note="응답 형식 지원 여부는 첫 상담에서 확인해요.")
        if provider != "codex-cli":
            raise ValueError("OpenAI API 또는 Codex CLI를 선택해 주세요.")
        choices, recommended = {}, "codex-default"
        try:
            for item in _codex_catalog():
                model = item.get("model") or item.get("id")
                if (not _model_valid(model) or item.get("hidden")
                        or "text" not in item.get("inputModalities", ["text"])):
                    continue
                efforts = [e["reasoningEffort"] for e in item.get("supportedReasoningEfforts", [])
                           if e.get("reasoningEffort") in CODEX_EFFORTS]
                default = item.get("defaultReasoningEffort")
                choices[model] = dict(id=model, name=item.get("displayName") or model, efforts=efforts,
                                      default_effort=default if default in efforts else "")
                if item.get("isDefault"):
                    recommended = model
        except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError):
            raise ValueError("Codex 모델 목록을 불러오지 못했어요. Codex 로그인과 연결을 확인해 주세요.") from None
        if not choices:
            raise ValueError("Codex에서 선택할 수 있는 대화 모델이 없습니다.")
        with self._lock:
            self._catalog, self._recommended = choices, recommended
            return dict(models=list(choices.values()), default=self._codex_choice(automatic=True)[0],
                        profile_effort=_codex_defaults()[1],
                        note="Codex에서 사용할 수 있는 모델을 불러왔어요.")

    def public(self):
        with self._lock:
            available = _codex_available()
            codex = self._codex_choice() if available else ("codex-default", "")
            model, effort = codex if self.provider == "codex-cli" else (self.api_model, self.api_effort)
            return dict(provider=self.provider, model=model, effort=effort, ready=self.ready,
                        api_model=self.api_model, api_effort=self.api_effort, codex_model=codex[0], codex_effort=codex[1],
                        codex_selection=self._codex_selection, codex_effort_selection=self._codex_effort_selection,
                        saved=self.saved, has_key=bool(self._key), codex=available, note=self.note)

    def _forget(self):
        if self.saved or self._prefs.exists():
            try:
                vault = _vault()
                if vault.get_password(self._service, "openai") is not None:
                    vault.delete_password(self._service, "openai")
                self._prefs.unlink(missing_ok=True)
            except Exception:
                raise ValueError("Windows 자격 증명 관리자에서 저장한 키를 삭제하지 못했습니다.") from None
            self.saved = False

    def connect(self, provider, model="", key="", effort="", save=False):
        with self._lock:
            if provider == "codex-cli":
                if not _codex_available():
                    raise ValueError("Codex CLI가 없습니다. Codex를 설치하거나 OpenAI API를 선택해 주세요.")
                if self._catalog and model not in ("", "codex-default") and model not in self._catalog:
                    raise ValueError("Codex 모델 목록을 다시 불러온 뒤 선택해 주세요.")
                target = model if model in self._catalog else self._codex_choice(automatic=True)[0]
                if effort and effort not in self._catalog.get(target, {}).get("efforts", []):
                    raise ValueError("선택한 Codex 모델에서 지원하는 추론 강도를 선택해 주세요.")
                self._codex_selection = model if model in self._catalog else "codex-default"
                self._codex_effort_selection = effort
                self.note = "Codex 설치를 확인했습니다. 로그인과 모델 사용 권한은 첫 상담에서 확인합니다."
            elif provider == "openai":
                model, key = model.strip(), key.strip()
                if (not _model_valid(model) or model == "codex-default"
                        or _NON_CHAT.search(model) or effort not in _EFFORTS):
                    raise ValueError("모델 이름과 추론 강도를 확인해 주세요.")
                key = key or self._key
                if key and key == model:
                    raise ValueError("모델 이름에 API 키를 입력하면 안 됩니다.")
                _verify(self._root, model, key)
                if save:
                    has_prefs = self._prefs.exists()
                    try:
                        vault = _vault()
                        self._prefs.parent.mkdir(parents=True, exist_ok=True)
                        write_atomic_bytes(self._prefs, json_bytes(dict(model=model, effort=effort)))
                        vault.set_password(self._service, "openai", key)
                    except Exception:
                        if not has_prefs:
                            self._prefs.unlink(missing_ok=True)
                        raise ValueError("Windows에 키를 저장하지 못했습니다. 저장 선택을 끄고 연결해 주세요.") from None
                    self.saved = True
                else:
                    self._forget()
                self._key = key
                self.api_model, self.api_effort = model, effort
                self.note = "모델 조회 권한을 확인했습니다. 실제 응답 생성과 결제 가능 여부는 첫 상담에서 확인합니다."
            else:
                raise ValueError("OpenAI API 또는 Codex CLI를 선택해 주세요.")
            self.provider, self.ready = provider, True
            return self.public()

    def settings(self):
        with self._lock:
            if not self.ready:
                raise ValueError("설정에서 AI 연결을 먼저 확인해 주세요.")
            if self.provider == "codex-cli":
                model, effort = self._codex_choice()
                if self._catalog and model != "codex-default" and model not in self._catalog:
                    raise ValueError("선택했던 Codex 모델을 사용할 수 없습니다. 설정에서 모델을 다시 선택해 주세요.")
                options = self._catalog.get(model, {}).get("efforts")
                if self._codex_effort_selection and effort not in (options or []):
                    raise ValueError("모델의 지원 옵션이 바뀌었어요. 추론 강도를 다시 선택해 주세요.")
                settings = dict(provider=self.provider, model=model, effort=effort, key="")
                # A deliberately selected Ultra setting is a choice for this run,
                # not a default to replace silently in brief roles.
                if self._codex_effort_selection == "ultra" or (options is not None and "low" not in options):
                    settings["allow_brief_effort"] = False
                return settings
            return dict(provider=self.provider, model=self.api_model, effort=self.api_effort, key=self._key)

    def clear(self):
        with self._lock:
            self.ready = False
            self._key = self.note = ""
            self._forget()
            return self.public()
