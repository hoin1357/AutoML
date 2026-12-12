"""Exercise the double-click entry point without a package download or a live server."""

import os
from pathlib import Path
import subprocess
import sys
import venv

import pytest


@pytest.mark.skipif(sys.platform != "win32", reason="Windows launcher")
def test_studio_setup_first_start_reopen_and_install_failure(tmp_path):
    root = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "처음 받은 AutoML"
    (checkout / "scripts").mkdir(parents=True)
    for name in ("AutoML.cmd", "scripts/setup.ps1", "pyproject.toml"):
        # A GitHub ZIP uses the committed LF endings even on Windows.
        (checkout / name).write_bytes((root / name).read_bytes().replace(b"\r\n", b"\n"))

    env = checkout / ".venv"
    venv.EnvBuilder(with_pip=False).create(env)
    packages = env / "Lib" / "site-packages"
    (packages / "pip.py").write_text(
        "from pathlib import Path\n"
        "import sys\n"
        "with open('installs', 'a') as f: print(sys.argv[-1], file=f)\n"
        "if Path('fail').exists(): sys.exit(2)\n"
    )
    for module in ("fastapi", "uvicorn", "python_multipart", "psutil", "openai", "openpyxl", "sklearn"):
        (packages / f"{module}.py").touch()
    harness = packages / "harness"
    harness.mkdir()
    (harness / "__init__.py").touch()
    (harness / "__main__.py").write_text("import sys\nassert sys.argv[1:] == ['doctor']\n")
    (harness / "studio.py").write_text("with open('launches', 'a') as f: f.write('x')\n")

    def launch():
        return subprocess.run(
            ["cmd.exe", "/d", "/c", "AutoML.cmd"], cwd=checkout, input=b"", capture_output=True,
            env={**os.environ, "PIP_NO_INDEX": "1"}, timeout=45,
        )

    for _ in range(2):
        result = launch()
        assert result.returncode == 0, (result.stdout + result.stderr).decode("utf8", errors="replace")
    assert (checkout / "installs").read_text().splitlines() == [".[api,research,model-lab,studio]"]
    assert (checkout / "launches").read_text() == "xx"

    (checkout / "pyproject.toml").write_text("# package list changed")
    (checkout / "fail").touch()
    assert launch().returncode != 0
    assert (checkout / "launches").read_text() == "xx"
