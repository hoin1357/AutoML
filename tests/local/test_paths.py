"""Root discovery must work without any archived reference bundle."""

from pathlib import Path

import pytest

from harness import paths


def checkout(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (root / "prompts").mkdir()
    (root / "prompts" / "manifest.json").write_text("{}", encoding="utf-8")
    return root.resolve()


@pytest.fixture
def outside_checkout(tmp_path, monkeypatch):
    # Pytest's temporary directory may itself be under the real repository.
    is_checkout = paths._is_checkout
    monkeypatch.setattr(paths, "_is_checkout", lambda root: root.is_relative_to(tmp_path) and is_checkout(root))
    monkeypatch.delenv("HARNESS_PROJECT_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_configured_checkout_needs_no_legacy_directory(tmp_path, monkeypatch):
    root = checkout(tmp_path / "checkout")
    monkeypatch.setenv("HARNESS_PROJECT_ROOT", str(root))
    assert paths.project_root() == root


@pytest.mark.parametrize("missing", ["pyproject.toml", "prompts/manifest.json"])
def test_configured_checkout_requires_both_markers(tmp_path, monkeypatch, missing):
    root = checkout(tmp_path / "checkout")
    (root / missing).unlink()
    monkeypatch.setenv("HARNESS_PROJECT_ROOT", str(root))
    with pytest.raises(ValueError, match="repository checkout"):
        paths.project_root()


def test_nested_working_directory_finds_checkout(tmp_path, monkeypatch):
    root = checkout(tmp_path / "checkout")
    nested = root / "work" / "nested"
    nested.mkdir(parents=True)
    monkeypatch.delenv("HARNESS_PROJECT_ROOT", raising=False)
    monkeypatch.chdir(nested)
    assert paths.project_root() == root


def test_module_location_finds_checkout_outside_working_directory(outside_checkout, monkeypatch):
    root = checkout(outside_checkout / "checkout")
    module = root / "src" / "harness" / "paths.py"
    module.parent.mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(module))
    assert paths.project_root() == root


def test_missing_checkout_has_clear_error(outside_checkout, monkeypatch):
    monkeypatch.setattr(paths, "__file__", str(outside_checkout / "paths.py"))
    with pytest.raises(FileNotFoundError, match="HARNESS_PROJECT_ROOT"):
        paths.project_root()
