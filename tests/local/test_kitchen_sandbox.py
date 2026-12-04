import json
import subprocess
from types import SimpleNamespace

import pytest

from harness.model_lab import _kitchen_sandbox as sandbox


@pytest.mark.parametrize(
    ("platform", "python_override", "distribution", "prefix", "interpreter", "bubblewrap"),
    [
        ("win32", None, None, ("C:/Windows/wsl.exe", "--exec"), "/usr/bin/python3", "/usr/bin/bwrap"),
        (
            "win32", "/opt/kitchen/bin/python", "Kitchen",
            ("C:/Windows/wsl.exe", "--distribution", "Kitchen", "--exec"),
            "/opt/kitchen/bin/python", "/usr/bin/bwrap",
        ),
        ("linux", None, None, (), "/usr/bin/current-python", "/opt/bin/bwrap"),
        ("linux2", "/opt/kitchen/bin/python", None, (), "/opt/kitchen/bin/python", "/opt/bin/bwrap"),
    ],
)
def test_runtime_dispatch_preserves_isolation(
    monkeypatch, platform, python_override, distribution, prefix, interpreter, bubblewrap,
):
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform=platform, executable="/usr/bin/current-python"))
    lookups = []

    def which(name):
        lookups.append(name)
        return {"wsl.exe": "C:/Windows/wsl.exe", "bwrap": "/opt/bin/bwrap"}[name]

    monkeypatch.setattr(sandbox.shutil, "which", which)
    for name, value in (
        ("HARNESS_KITCHEN_PYTHON", python_override), ("HARNESS_KITCHEN_WSL_DISTRO", distribution),
    ):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    assert sandbox._runtime() == (prefix, interpreter)

    def discover(command, **kwargs):
        assert command == [*prefix, interpreter, "-I", "-c", sandbox._RUNTIME_PROBE]
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=json.dumps([
            "/usr/bin/python3.12", "/usr/lib/python3.12", ["/opt/kitchen/site-packages"],
            {"/usr/lib": None, "/lib": "usr/lib"},
        ]))

    monkeypatch.setattr(sandbox.subprocess, "run", discover)
    command = sandbox._sandbox_command.__wrapped__(prefix, interpreter)
    assert lookups == (["wsl.exe"] if prefix else ["bwrap"])
    assert command[0] == bubblewrap
    assert {"--unshare-all", "--unshare-net", "--disable-userns", "--clearenv"} <= set(command)
    assert command[command.index("--cap-drop") + 1] == "ALL"
    index = command.index("/opt/kitchen/site-packages")
    assert command[index - 1:index + 2] == ("--ro-bind", "/opt/kitchen/site-packages", "/packages/0")
    wrapped = sandbox._wrapped_command(prefix, command, 120)
    assert wrapped[:len(prefix) + 5] == [*prefix, "/usr/bin/timeout", "--signal=KILL", "120s", bubblewrap, "--unshare-all"]


def test_runtime_probe_reports_only_importable_modules(monkeypatch):
    monkeypatch.setenv("HARNESS_KITCHEN_BACKEND", "linux_bwrap")
    monkeypatch.setattr(sandbox, "_runtime", lambda: ((), "/usr/bin/python3"))

    def sandbox_command(prefix, interpreter, modules):
        assert prefix == ()
        assert interpreter == "/usr/bin/python3"
        assert modules == ("numpy", "missing_module", "sklearn")
        return ("/usr/bin/bwrap", "--unshare-all")

    monkeypatch.setattr(sandbox, "_sandbox_command", sandbox_command)

    def run(command, **kwargs):
        assert command == ["/usr/bin/timeout", "--signal=KILL", "45s", "/usr/bin/bwrap", "--unshare-all"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        return SimpleNamespace(stdout=b'["sklearn", "numpy"]')

    monkeypatch.setattr(sandbox.subprocess, "run", run)
    assert sandbox.installed_runtime_modules(["numpy", "missing_module", "sklearn", "numpy"]) == ("numpy", "sklearn")
    with pytest.raises(ValueError, match="top-level module names"):
        sandbox.installed_runtime_modules(["sklearn.metrics"])


def test_native_runtime_requires_bubblewrap_before_probing_python(monkeypatch):
    monkeypatch.setattr(sandbox.shutil, "which", lambda _name: None)

    def unexpected_probe(*_args, **_kwargs):
        pytest.fail("Python discovery ran without Bubblewrap on native Linux")

    monkeypatch.setattr(sandbox.subprocess, "run", unexpected_probe)
    with pytest.raises(sandbox.SandboxError, match="requires Bubblewrap"):
        sandbox._sandbox_command.__wrapped__((), "/usr/bin/python3")


@pytest.mark.parametrize(
    ("platform", "error"),
    [("win32", "requires WSL2"), ("darwin", "requires Linux or WSL2")],
)
def test_runtime_rejects_unavailable_linux_backend(monkeypatch, platform, error):
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(sandbox.shutil, "which", lambda _name: None)
    with pytest.raises(sandbox.SandboxError, match=error):
        sandbox._runtime()
