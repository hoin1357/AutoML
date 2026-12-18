import importlib.util
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from harness import dot_windows_private as private
from harness import studio


def _fixture_module(name):
    script = Path(__file__).resolve().parents[1] / "qa" / "studio_dot_windows_smoke.py"
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("directory", [True, False])
def test_static_native_dacl_policy_has_only_user_and_system(directory):
    user = "S-1-5-21-1-2-3-1001"
    wanted = [(sid, 0, 3 if directory else 0, 0x1F01FF) for sid in (user, "S-1-5-18")]
    private._validate_mask(wanted, user, directory=directory)
    for bad in [
        wanted[:1], wanted + [("S-1-1-0", 0, 0, 0x1F01FF)], [wanted[0], wanted[0]],
        [(user, 0, 16, 0x1F01FF), wanted[1]], [(user, 0, 3 if directory else 0, 1), wanted[1]],
    ]:
        with pytest.raises(OSError):
            private._validate_mask(bad, user, directory=directory)


def test_dot_only_instance_never_touches_provider_settings_or_enables_resume(tmp_path, monkeypatch):
    def no_connection(*_args, **_kwargs):
        raise AssertionError("Do not open provider settings or the OS vault in a Dot-only instance.")

    monkeypatch.setenv("AUTOML_DESKTOP", "1")
    monkeypatch.setattr(studio, "Connection", no_connection)
    monkeypatch.setattr(studio.desktop, "Picker", no_connection)
    site = TestClient(studio.create_app(tmp_path / "only", "http://127.0.0.1:9331", "secret", dot_only=True),
                      base_url="http://127.0.0.1:9331")
    assert site.get("/api/settings").status_code == 401
    assert site.post("/api/session", headers={"x-studio": "1", "x-launch": "secret"}).status_code == 200
    assert site.get("/api/settings").json()["provider"] == "dot_assisted"
    ident = "1" * 32
    for endpoint in ("/api/settings", "/api/models", "/api/clear", "/api/projects", "/api/upload",
                     f"/api/projects/{ident}/resume", f"/api/projects/{ident}/predict",
                     f"/api/projects/{ident}/delete"):
        assert site.post(endpoint, headers={"x-studio": "1"}, json={}).status_code == 403


@pytest.mark.skipif(os.name != "nt", reason="local NTFS and Win32 object permissions")
def test_windows_exact_native_owner_and_replacement(tmp_path):
    _fixture_module("native")._check_native(tmp_path.resolve(strict=True))


def test_real_studio_request_and_cancellation_no_provider_or_fit(tmp_path, monkeypatch):
    original_umask = os.umask(0o022)
    os.umask(original_umask)
    monkeypatch.delenv("HARNESS_REFEREE_LEDGER", raising=False)
    def no_connection(*_args, **_kwargs):
        raise AssertionError("Do not initialize a model provider.")
    monkeypatch.setattr(studio, "Connection", no_connection)
    try:
        _fixture_module("real_app")._check_studio(tmp_path.resolve(strict=True))
    finally:
        os.umask(original_umask)
