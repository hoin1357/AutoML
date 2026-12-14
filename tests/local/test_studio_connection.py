import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from harness import studio_connection as studio


pytestmark = pytest.mark.local_contract
KEY = "sk-example-session-only"


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    for name in ("OPENAI_API_KEY", "AUTOML_PROVIDER", "AUTOML_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    fake = MagicMock()
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setattr(studio, "_codex_available", lambda: True)
    return fake.OpenAI


def test_memory_only_uses_explicit_key_and_codex_never_gets_it(tmp_path, sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-example-old")
    connection = studio.Connection(tmp_path)
    assert connection.public()["has_key"] and not connection.public()["ready"]
    with pytest.raises(ValueError, match="연결"):
        connection.settings()
    info = connection.connect("openai", "example", key=KEY, effort="high")
    assert info["ready"] and not info["saved"] and KEY not in str(info)
    assert sdk.call_args.kwargs["api_key"] == KEY
    assert sdk.call_args.kwargs["base_url"] == "https://api.openai.com/v1"
    sdk.return_value.__enter__.return_value.models.retrieve.assert_called_once_with("example")
    connection.connect("openai", "example-2")
    assert connection.settings()["key"] == KEY
    assert not list(tmp_path.iterdir())
    connection.connect("codex-cli", "example")
    assert connection.settings()["key"] == ""
    assert not connection.clear()["has_key"]
    assert not connection.public()["ready"]


def test_windows_vault_roundtrip_and_clear(tmp_path, sdk, monkeypatch):
    store = {}
    vault = MagicMock()
    vault.get_password.side_effect = lambda service, name: store.get((service, name))
    vault.set_password.side_effect = lambda service, name, key: store.update({(service, name): key})
    vault.delete_password.side_effect = lambda service, name: store.pop((service, name))
    monkeypatch.setattr(studio, "_vault", lambda: vault)
    client = studio.Connection(tmp_path)
    assert client.connect("openai", "example", key=KEY, effort="high", save=True)["saved"]
    prefs = tmp_path / "var/studio/connection.json"
    assert json.loads(prefs.read_bytes()) == {"model": "example", "effort": "high"}
    restored = studio.Connection(tmp_path)
    assert restored.public()["saved"] and not restored.public()["ready"]
    assert KEY not in str(restored.public())
    sdk.return_value.__enter__.return_value.models.list.return_value.data = [SimpleNamespace(id="example")]
    listing = restored.models("openai")
    assert listing["default"] == "example" and KEY not in str(listing)
    assert sdk.call_args.kwargs["api_key"] == KEY
    restored.connect("openai", "example", save=True)
    assert restored.settings()["key"] == KEY
    restored.clear()
    assert not prefs.exists() and not store


def test_vault_failure_no_plaintext_fallback(tmp_path, sdk, monkeypatch):
    vault = MagicMock()
    vault.set_password.side_effect = OSError(KEY)
    monkeypatch.setattr(studio, "_vault", lambda: vault)
    client = studio.Connection(tmp_path)
    with pytest.raises(ValueError, match="저장") as exc:
        client.connect("openai", "example", key=KEY, save=True)
    assert KEY not in str(exc.value)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]
    assert not client.public()["ready"]
    assert client.connect("openai", "example", key=KEY)["ready"]


@pytest.mark.parametrize("code", [401, 403, 404, 429, 500])
def test_failed_sdk_call_is_sanitized_and_does_not_store_key(tmp_path, sdk, code):
    error = RuntimeError(f"provider message with {KEY}")
    error.status_code = code
    sdk.return_value.__enter__.return_value.models.retrieve.side_effect = error
    client = studio.Connection(tmp_path)
    with pytest.raises(ValueError) as exc:
        client.connect("openai", "example", key=KEY, save=True)
    assert KEY not in str(exc.value) and not client.public()["has_key"]
    assert not list(tmp_path.iterdir())


def test_rejects_key_pasted_into_model_and_unavailable_codex(tmp_path, sdk, monkeypatch):
    client = studio.Connection(tmp_path)
    with pytest.raises(ValueError):
        client.connect("openai", KEY, key=KEY)
    with pytest.raises(ValueError):
        client.connect("openai", "gpt-image-1", key=KEY)
    monkeypatch.setattr(studio, "_codex_available", lambda: False)
    with pytest.raises(ValueError, match="Codex CLI"):
        client.connect("codex-cli", "example")
    assert not client.public()["ready"]
    sdk.assert_not_called()


def test_api_models_are_live_filtered_and_never_store_the_typed_key(tmp_path, sdk):
    client = studio.Connection(tmp_path)
    assert client.public()["api_model"] == ""
    with pytest.raises(ValueError, match="API 키"):
        client.models("openai")
    sdk.assert_not_called()
    api = sdk.return_value.__enter__.return_value
    api.models.list.return_value.data = [SimpleNamespace(id=name) for name in (
        "future-text", "future-text", "ft:future:org:task:0", "gpt-image-1", "text-embedding-3-small",
        "gpt-realtime", "tts-1", "whisper-1", "dall-e-3", "bad id", KEY,
    )]
    listing = client.models("openai", f" {KEY} ")
    assert listing["default"] == "" and KEY not in str(listing)
    assert [item["id"] for item in listing["models"]] == ["future-text", "ft:future:org:task:0"]
    assert sdk.call_args.kwargs["api_key"] == KEY
    assert sdk.call_args.kwargs["base_url"] == "https://api.openai.com/v1"
    assert not client.public()["has_key"] and not client.public()["ready"]
    assert not list(tmp_path.iterdir())
    client.connect("openai", "future-text", key=KEY)
    api.models.list.return_value.data = [SimpleNamespace(id="new-text")]
    changed = client.models("openai", "another-key")
    assert sdk.call_args.kwargs["api_key"] == "another-key" and changed["default"] == ""
    assert changed["models"] == [dict(id="new-text", name="new-text", efforts=[])]
    assert client.settings()["key"] == KEY
    api.responses.create.assert_not_called()


def test_api_model_list_errors_are_sanitized(tmp_path, sdk):
    client = studio.Connection(tmp_path)
    api = sdk.return_value.__enter__.return_value
    api.models.list.return_value.data = []
    with pytest.raises(ValueError, match="대화 모델"):
        client.models("openai", KEY)
    error = RuntimeError(f"provider message with {KEY}")
    error.status_code = 401
    api.models.list.side_effect = error
    with pytest.raises(ValueError, match="인증") as exc:
        client.models("openai", KEY)
    assert KEY not in str(exc.value) and not client.public()["has_key"]


def test_codex_picker_selection_and_automatic_profile(tmp_path, sdk, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('model="local"\nmodel_reasoning_effort="high"', encoding="utf-8")
    entries = [
        dict(model="local", supportedReasoningEfforts=[dict(reasoningEffort="high")]),
        dict(id="other", model="pick", isDefault=True, displayName="Pick me",
             supportedReasoningEfforts=[dict(reasoningEffort="low")], defaultReasoningEffort="low"),
        dict(model="hidden", hidden=True), dict(model="pictures", inputModalities=["image"]),
        dict(model="bad id"), dict(model=KEY),
    ]
    monkeypatch.setattr(studio, "_codex_catalog", lambda: entries)
    client = studio.Connection(tmp_path)
    listing = client.models("codex-cli")
    assert listing["default"] == "local" and KEY not in str(listing)
    assert [m["id"] for m in listing["models"]] == ["local", "pick"]
    assert listing["models"][1]["name"] == "Pick me"
    assert listing["models"][1]["efforts"] == ["low"]
    assert not client.public()["ready"]
    with pytest.raises(ValueError, match="목록"):
        client.connect("codex-cli", "hidden")
    assert client.connect("codex-cli", "pick")["codex_selection"] == "pick"
    assert client.settings() == dict(provider="codex-cli", model="pick", effort="low", key="")
    assert client.models("codex-cli")["default"] == "local"
    assert client.settings()["model"] == "pick"
    assert client.connect("codex-cli", "codex-default")["codex_selection"] == "codex-default"
    assert client.settings() == dict(provider="codex-cli", model="local", effort="high", key="", allow_brief_effort=False)
    config.unlink()
    assert client.models("codex-cli")["default"] == "pick"
    assert client.settings()["model"] == "pick"
    client.connect("codex-cli", "local")
    entries.pop(0)
    client.models("codex-cli")
    with pytest.raises(ValueError, match="다시 선택"):
        client.settings()
    assert client.connect("codex-cli", "codex-default")["model"] == "pick"
    sdk.assert_not_called()


def test_codex_effort_tracks_selected_model_without_changing_profile_or_api(tmp_path, sdk, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('model="local"\nmodel_reasoning_effort="high"', encoding="utf8")
    original = config.read_bytes()
    entries = [dict(model="local", supportedReasoningEfforts=[
        dict(reasoningEffort=e) for e in ("low", "high", "max", "ultra", "persistent")]),
        dict(model="small", supportedReasoningEfforts=[dict(reasoningEffort="low")], defaultReasoningEffort="low")]
    monkeypatch.setattr(studio, "_codex_catalog", lambda: entries)
    client = studio.Connection(tmp_path)
    client.connect("openai", "api", key=KEY, effort="medium")
    listing = client.models("codex-cli")
    assert listing["profile_effort"] == "high" and listing["models"][0]["efforts"][-1] == "persistent"
    info = client.connect("codex-cli", "codex-default", effort="persistent")
    assert info["codex_effort_selection"] == info["effort"] == "persistent"
    assert info["api_effort"] == "medium" and info["codex_selection"] == "codex-default"
    assert client.settings() == dict(provider="codex-cli", model="local", effort="persistent", key="")
    with pytest.raises(ValueError, match="추론 강도"):
        client.connect("codex-cli", "small", effort="high")
    assert client.settings()["effort"] == "persistent"
    entries[0]["supportedReasoningEfforts"].pop()
    client.models("codex-cli")
    with pytest.raises(ValueError, match="다시 선택"):
        client.settings()
    info = client.connect("codex-cli", "local", effort="")
    assert info["codex_effort_selection"] == "" and client.settings()["effort"] == "high"
    assert client.connect("codex-cli", "small", effort="low")["effort"] == "low"
    assert config.read_bytes() == original


def test_codex_model_discovery_is_readonly_paginated_and_uses_the_worker_cli(tmp_path, sdk, monkeypatch):
    monkeypatch.setenv("CODEX_APP_RUNTIME_CLI_PATH", "runtime-cli")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setattr(studio.shutil, "which", lambda path: path)
    popen = MagicMock()
    monkeypatch.setattr(studio.subprocess, "Popen", popen)
    proc = popen.return_value.__enter__.return_value
    proc.poll.return_value = None
    proc.stdout = iter(json.dumps(message) for message in (
        dict(id=1, result={}), dict(method="notification"),
        dict(id=2, result=dict(data=[dict(model="first", isDefault=True)], nextCursor="next")),
        dict(id=3, result=dict(data=[dict(model="second")])),
    ))
    listing = studio.Connection(tmp_path).models("codex-cli")
    assert [m["id"] for m in listing["models"]] == ["first", "second"]
    assert popen.call_args.args[0][:2] == ["runtime-cli", "app-server"]
    assert "OPENAI_API_KEY" not in popen.call_args.kwargs["env"]
    sent = [json.loads(call.args[0]) for call in proc.stdin.write.call_args_list]
    assert [m["method"] for m in sent] == ["initialize", "initialized", "model/list", "model/list"]
    assert sent[-1]["params"]["cursor"] == "next"
    proc.stdin.close.assert_called_once()
    sdk.assert_not_called()


def test_codex_models_error_relays_no_raw_message_and_keeps_default(tmp_path, sdk, monkeypatch):
    monkeypatch.setattr(studio, "_codex_catalog", MagicMock(side_effect=OSError(KEY)))
    client = studio.Connection(tmp_path)
    with pytest.raises(ValueError, match="Codex") as exc:
        client.models("codex-cli")
    assert KEY not in str(exc.value)
    assert client.connect("codex-cli")["model"] == "codex-default"
    sdk.assert_not_called()


def test_codex_reads_selected_profile_without_carrying_api_settings(tmp_path, sdk):
    config = tmp_path / "config.toml"
    config.write_text('model="default-model"\nmodel_reasoning_effort="high"\nprofile="assistant"\n'
                      '[profiles.assistant]\nmodel="profile-model"\n'
                      'model_reasoning_effort="low"\nprivate_token="hidden-value"\n', encoding="utf-8")
    client = studio.Connection(tmp_path)
    api = client.connect("openai", "api-model", key=KEY, effort="medium")
    assert api["codex_model"] == "profile-model" and api["codex_effort"] == "low"
    with pytest.raises(ValueError, match="추론 강도"):
        client.connect("codex-cli", "stale-browser-model", effort="medium")
    public = client.connect("codex-cli", "codex-default")
    assert public["api_model"] == "api-model" and public["api_effort"] == "medium"
    assert public["model"] == "profile-model" and public["effort"] == "low"
    assert "hidden-value" not in str(public) and KEY not in str(public)
    first = client.settings()
    assert first == dict(provider="codex-cli", model="profile-model", effort="low", key="")
    config.write_text('model="updated-model"\nmodel_reasoning_effort="high"', encoding="utf-8")
    assert client.public()["codex_model"] == "updated-model"
    assert client.settings() == dict(provider="codex-cli", model="updated-model", effort="high", key="")
    assert first["model"] == "profile-model"
    assert sdk.call_count == 1


@pytest.mark.parametrize("content", [None, b"malformed = = ", b"\xff", b'model="sk-fake"\nmodel_reasoning_effort=[]'])
def test_codex_uses_cli_defaults_without_a_usable_config(tmp_path, sdk, content, monkeypatch):
    from harness.studio_worker import _transport

    monkeypatch.setattr("harness.broker.codex_transport.shutil.which", lambda _: __file__)
    if content is not None:
        (tmp_path / "config.toml").write_bytes(content)
    client = studio.Connection(tmp_path)
    info = client.connect("codex-cli")
    assert info["ready"] and info["model"] == "codex-default" and info["effort"] == ""
    assert client.settings() == dict(provider="codex-cli", model="codex-default", effort="", key="")
    assert _transport(client.settings()).run_spec()["reasoning_effort"] is None
    sdk.assert_not_called()


def test_codex_home_and_explicit_environment_model(tmp_path, sdk, monkeypatch):
    from pathlib import Path

    monkeypatch.delenv("CODEX_HOME")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".codex"
    home.mkdir()
    (home / "config.toml").write_text('model="codex-user"\nmodel_reasoning_effort="xhigh"', encoding="utf-8")
    monkeypatch.setenv("AUTOML_PROVIDER", "codex-cli")
    monkeypatch.setenv("AUTOML_MODEL", "codex-default")
    client = studio.Connection(tmp_path)
    assert client.connect("codex-cli")["model"] == "codex-user"
    assert client.settings()["effort"] == "xhigh"
    monkeypatch.setenv("AUTOML_MODEL", "operator-override")
    assert studio.Connection(tmp_path).connect("codex-cli")["model"] == "operator-override"
    sdk.assert_not_called()


def test_codex_connection_endpoint_requires_no_model(tmp_path, sdk, monkeypatch):
    from fastapi.testclient import TestClient
    from harness.studio import create_app

    monkeypatch.delenv("AUTOML_DESKTOP", raising=False)
    (tmp_path / "config.toml").write_text('model="my-local-model"\nmodel_reasoning_effort="high"', encoding="utf-8")
    origin = "http://127.0.0.1:41897"
    app = create_app(tmp_path / "projects", origin, "launch", root=tmp_path)
    with TestClient(app, base_url=origin, headers={"X-Studio": "1"}) as browser:
        assert browser.post("/api/session", headers={"X-Launch": "launch"}).is_success
        settings = browser.post("/api/settings", json={"provider": "codex-cli"}).json()
        assert settings["model"] == "my-local-model" and settings["effort"] == "high" and settings["ready"]
        assert browser.post("/api/settings", json={"provider": "openai", "key": KEY}).is_error
    sdk.assert_not_called()


def test_model_discovery_endpoint_requires_session_and_passes_selection(tmp_path, sdk, monkeypatch):
    from fastapi.testclient import TestClient
    from harness.studio import create_app

    monkeypatch.delenv("AUTOML_DESKTOP", raising=False)
    monkeypatch.setattr(studio, "_codex_catalog", lambda: [dict(model="base", isDefault=True),
                        dict(model="pick", supportedReasoningEfforts=[dict(reasoningEffort="ultra")])])
    sdk.return_value.__enter__.return_value.models.list.return_value.data = [SimpleNamespace(id="api-new")]
    origin = "http://127.0.0.1:41897"
    app = create_app(tmp_path / "projects", origin, "launch", root=tmp_path)
    with TestClient(app, base_url=origin, headers={"X-Studio": "1"}) as browser:
        assert browser.post("/api/models", json={"provider": "codex-cli"}).status_code == 401
        assert browser.post("/api/session", headers={"X-Launch": "launch"}).is_success
        assert browser.post("/api/models", json={"provider": "openai"}).status_code == 400
        response = browser.post("/api/models", json={"provider": "openai", "key": KEY})
        assert response.json()["models"][0]["id"] == "api-new" and KEY not in response.text
        assert not browser.get("/api/settings").json()["has_key"]
        listing = browser.post("/api/models", json={"provider": "codex-cli"}).json()
        assert listing["default"] == "base" and listing["models"][1]["id"] == "pick"
        for effort in ("max", "bad"):
            assert browser.post("/api/settings", json={"provider": "codex-cli", "model": "pick",
                                                       "effort": effort}).is_error
        settings = browser.post("/api/settings", json={"provider": "codex-cli", "model": "pick", "effort": "ultra"}).json()
        assert settings["model"] == settings["codex_selection"] == "pick"
        assert browser.get("/api/settings").json()["effort"] == "ultra"
