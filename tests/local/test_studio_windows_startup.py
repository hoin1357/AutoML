import pytest

from harness import studio


def test_windows_loads_inference_runtime_before_serving(monkeypatch):
    calls = []
    monkeypatch.setattr(studio, "import_module", lambda *args: calls.append(args))

    studio._warm_windows_inference("linux")
    studio._warm_windows_inference("win32")

    assert calls == [(".studio_prediction", "harness")]


def test_windows_allows_studio_without_optional_model_extra(monkeypatch):
    def missing(*_):
        raise ModuleNotFoundError("optional model dependency not installed", name="duckdb")

    monkeypatch.setattr(studio, "import_module", missing)
    studio._warm_windows_inference("win32")


def test_windows_does_not_hide_broken_install(monkeypatch):
    def broken(*_):
        raise ModuleNotFoundError("internal module unexpectedly missing", name="harness.studio_prediction")

    monkeypatch.setattr(studio, "import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="internal module"):
        studio._warm_windows_inference("win32")
