
import sys
from types import SimpleNamespace

import pytest

from harness.setup import doctor, verify_openai

pytestmark = pytest.mark.local_contract


def test_openai_unset_skips_api_client(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "openai", None)
    assert verify_openai(tmp_path, "example-model") == {"status": "NEEDS_USER_CONFIGURATION"}


def test_openai_uses_ignored_settings_and_omits_key_from_result(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    key = "sk-example-do-not-print"
    (tmp_path / ".env.local").write_text(f"OPENAI_API_KEY={key}\n", encoding="utf-8")
    seen = []

    class FakeClient:
        def __init__(self, **options):
            assert options["api_key"] == key
            assert options["max_retries"] == 0
            assert options["base_url"] == "https://api.openai.com/v1"
            self.models = SimpleNamespace(retrieve=seen.append)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeClient))
    assert doctor(tmp_path)["openai"]["key_present"] is True
    actual = verify_openai(tmp_path, "example-model")
    assert actual == {"status": "VERIFIED_MODEL_ACCESS", "model": "example-model"}
    assert seen == ["example-model"]
    assert key not in str(actual)
