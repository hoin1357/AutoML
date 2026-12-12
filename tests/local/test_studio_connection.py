import json
import sys
from unittest.mock import MagicMock

import pytest

from harness import studio_connection as studio


pytestmark = pytest.mark.local_contract
KEY = "sk-example-session-only"


@pytest.fixture
def sdk(monkeypatch):
    for name in ("OPENAI_API_KEY", "AUTOML_PROVIDER", "AUTOML_MODEL"):
        monkeypatch.delenv(name, raising=False)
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
    monkeypatch.setattr(studio, "_codex_available", lambda: False)
    with pytest.raises(ValueError, match="Codex CLI"):
        client.connect("codex-cli", "example")
    assert not client.public()["ready"]
    sdk.assert_not_called()
