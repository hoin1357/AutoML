
import importlib.util
import os
import platform
import struct
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _local_settings(root):
    path = root / ".env.local"
    if not path.is_file() or importlib.util.find_spec("dotenv") is None:
        return {}
    from dotenv import dotenv_values

    return dotenv_values(path, interpolate=False)


def openai_key(root):
    return os.getenv("OPENAI_API_KEY") or _local_settings(root).get("OPENAI_API_KEY")


def doctor(root):
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "native_windows_x64": (
            os.name == "nt" and struct.calcsize("P") == 8
            and platform.machine().lower() in {"amd64", "x86_64"}
        ),
        "pip": _installed("pip"),
        "openai": {"sdk": _installed("openai"), "key_present": bool(openai_key(root)), "live_status": "NOT_RUN"},
        "git_publish": "PENDING",
    }


def verify_openai(root, model, *, key=None):
    """Explicit read-only model access check, with credentials kept out of results."""
    key = openai_key(root) if key is None else key
    if not key:
        return {"status": "NEEDS_USER_CONFIGURATION"}
    try:
        from openai import OpenAI
    except ImportError:
        return {"status": "SDK_MISSING"}
    try:
        with OpenAI(
            api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=15,
        ) as client:
            client.models.retrieve(model)
    except Exception as error:
        code = getattr(error, "status_code", None)
        return {"status": "BLOCKED" if code in {401, 403, 404} else "FAILED", "http_status": code}
    return {"status": "VERIFIED_MODEL_ACCESS", "model": model}


def setup_questions(root):
    result = doctor(root)
    questions = []
    if not result["openai"]["key_present"]:
        questions.append({"service": "openai", "status": "NEEDS_USER_CONFIGURATION",
                          "action": "추후 OPENAI_API_KEY를 PC의 환경변수나 .env.local에 직접 설정하세요."})
    questions.append({"service": "openai", "status": "NOT_RUN",
                      "action": "실제 생성 호출 전에 모델과 회당·전체 비용 상한을 정하세요."})
    return questions
