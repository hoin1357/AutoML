"""One local Studio session. Only the worker receives the private settings."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from threading import RLock

from ._artifact_io import json_bytes, write_atomic_bytes
from .setup import _local_settings, verify_openai


_DEFAULT_MODEL = "gpt-6.3-astra"
_EFFORTS = {"", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}


def _model_valid(model):
    return (isinstance(model, str) and not model.lower().startswith("sk-")
            and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", model)))


def _codex_available():
    return bool(shutil.which(os.getenv("CODEX_APP_RUNTIME_CLI_PATH") or "codex"))


def _vault():
    # Pin the OS backend. Never fall back to a third-party or plaintext keyring.
    from keyring.backends.Windows import WinVaultKeyring

    return WinVaultKeyring()


def _verify(root, model, key):
    if not key:
        raise ValueError("OpenAI API 키를 입력해 주세요.")
    check = verify_openai(root, model, key=key)
    if check["status"] == "VERIFIED_MODEL_ACCESS":
        return
    if check["status"] == "SDK_MISSING":
        raise ValueError("OpenAI 연결 모듈이 없습니다. AutoML 시작 파일로 다시 실행해 주세요.")
    raise ValueError({
        401: "API 키를 확인해 주세요. OpenAI에서 인증되지 않았습니다.",
        403: "이 키에 모델 조회 권한이 없습니다. 프로젝트 권한을 확인해 주세요.",
        404: "모델 이름 또는 이 프로젝트에서 사용할 수 있는 모델을 확인해 주세요.",
        429: "OpenAI 요청 한도에 도달했습니다. 사용량과 잔액을 확인해 주세요.",
    }.get(check.get("http_status"), "OpenAI에 연결할 수 없습니다. 인터넷 연결을 확인하고 다시 시도해 주세요."))


class Connection:
    def __init__(self, root: Path):
        self._root = Path(root).resolve()
        self._lock = RLock()
        self._prefs = self._root / "var" / "studio" / "connection.json"
        scope = sha256(os.path.normcase(str(self._root)).encode()).hexdigest()[:24]
        self._service = f"AutoML-Studio-{scope}"
        defaults = {**_local_settings(self._root), **os.environ}
        self.provider = "codex-cli" if defaults.get("AUTOML_PROVIDER") == "codex-cli" else "openai"
        self.model = defaults.get("AUTOML_MODEL")
        if not _model_valid(self.model):
            self.model = _DEFAULT_MODEL
        self.effort = "high"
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
                    self.model, self.effort = prefs["model"], prefs["effort"]
            except Exception:
                self.note = "저장된 연결을 읽지 못했습니다. API 키와 모델을 다시 확인해 주세요."

    def public(self):
        with self._lock:
            return dict(provider=self.provider, model=self.model, effort=self.effort, ready=self.ready,
                        saved=self.saved, has_key=bool(self._key), codex=_codex_available(), note=self.note)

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

    def connect(self, provider, model, key="", effort="", save=False):
        model, key = model.strip(), key.strip()
        if not _model_valid(model) or effort not in _EFFORTS:
            raise ValueError("모델 이름과 추론 수준을 확인해 주세요.")
        with self._lock:
            if provider == "codex-cli":
                if not _codex_available():
                    raise ValueError("Codex CLI가 없습니다. Codex를 설치하거나 OpenAI API를 선택해 주세요.")
                self.note = "Codex 설치를 확인했습니다. 로그인과 모델 사용 권한은 첫 상담에서 확인합니다."
            elif provider == "openai":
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
                self.note = "모델 조회 권한을 확인했습니다. 실제 응답 생성과 결제 가능 여부는 첫 상담에서 확인합니다."
            else:
                raise ValueError("OpenAI API 또는 Codex CLI를 선택해 주세요.")
            self.provider, self.model, self.effort, self.ready = provider, model, effort, True
            return self.public()

    def settings(self):
        with self._lock:
            if not self.ready:
                raise ValueError("설정에서 AI 연결을 먼저 확인해 주세요.")
            return dict(provider=self.provider, model=self.model, effort=self.effort,
                        key=self._key if self.provider == "openai" else "")

    def clear(self):
        with self._lock:
            self.ready = False
            self._key = self.note = ""
            self._forget()
            return self.public()
