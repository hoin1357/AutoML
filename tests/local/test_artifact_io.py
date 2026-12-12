from pathlib import Path
from unittest.mock import Mock

import pytest

from harness import _artifact_io


@pytest.fixture
def staged_directory(tmp_path):
    staging = tmp_path / "stage" / "result"
    staging.mkdir(parents=True)
    (staging / "receipt.json").write_bytes(b"{}")
    return staging, tmp_path / "result"


@pytest.mark.parametrize("error_type, winerror", [(PermissionError, 5), (OSError, 32)])
def test_staged_directory_publish_retries_transient_locks(staged_directory, monkeypatch, error_type, winerror):
    staging, destination = staged_directory
    real_rename = Path.rename
    lock_error = error_type("staged directory is locked")
    lock_error.winerror = winerror
    backoff = Mock()
    monkeypatch.setattr(_artifact_io, "sleep", backoff)

    def rename(path, target):
        if backoff.call_count < 2:
            raise lock_error
        return real_rename(path, target)

    monkeypatch.setattr(Path, "rename", rename)

    _artifact_io.publish_staged_directory(staging, destination)

    assert backoff.call_count == 2
    assert not staging.exists()
    assert (destination / "receipt.json").read_bytes() == b"{}"


def test_staged_directory_publish_stops_at_retry_limit(staged_directory, monkeypatch):
    staging, destination = staged_directory
    lock_error = PermissionError("staged directory is locked")
    rename = Mock(side_effect=lock_error)
    backoff = Mock()
    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(_artifact_io, "sleep", backoff)

    with pytest.raises(PermissionError) as failure:
        _artifact_io.publish_staged_directory(staging, destination, retries=2)

    assert failure.value is lock_error
    assert rename.call_count == 3
    assert [call.args[0] for call in backoff.call_args_list] == [0.05, 0.10]
    assert staging.is_dir()
    assert not destination.exists()


def test_staged_directory_publish_rejects_existing_destination(staged_directory):
    staging, destination = staged_directory
    destination.mkdir()

    with pytest.raises(ValueError, match="Artifact output path already exists"):
        _artifact_io.publish_staged_directory(staging, destination)

    assert staging.is_dir()
    assert not list(destination.iterdir())


def test_staged_directory_publish_rejects_destination_created_during_backoff(staged_directory, monkeypatch):
    staging, destination = staged_directory
    rename = Mock(side_effect=PermissionError("staged directory is locked"))
    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(_artifact_io, "sleep", lambda _delay: destination.mkdir())

    with pytest.raises(ValueError, match="Artifact output path already exists"):
        _artifact_io.publish_staged_directory(staging, destination)

    assert rename.call_count == 1
    assert staging.is_dir()
    assert not list(destination.iterdir())


def test_staged_directory_publish_reports_conflict_from_rename(staged_directory, monkeypatch):
    staging, destination = staged_directory

    def rename(_path, target):
        target.mkdir()
        raise FileExistsError(target)

    monkeypatch.setattr(Path, "rename", rename)

    with pytest.raises(ValueError, match="Artifact output path already exists"):
        _artifact_io.publish_staged_directory(staging, destination)

    assert staging.is_dir()
    assert not list(destination.iterdir())
