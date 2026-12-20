"""Build a sealed, invented-only ACPI/TCG guest without a host mount.

Run with the clean Python venv declared by cloud_first_run_qemu.lock.
Only stock app source, its pre-existing synthetic probe/helpers, explicit
interpreter files/dependencies, and distro executables enter the cpio.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile

APP = Path("/work/automl")
ENV = Path("/opt/automl-fixture")
APP_TREES = ("src", "prompts", "schemas")
APP_FILES = ("pyproject.toml", "tests/qa/studio_cloud_first_run_probe.py")
SYSTEM_EXECUTABLES = ("/usr/bin/bwrap", "/usr/bin/timeout")
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".git", ".pytest_cache",
                                "site-packages", "tests", "test")
FIT_RECEIPT = {"scope": "invented-only", "rows": 80, "guard": "linux_bwrap", "studio": "search_only",
               "measured_ml_candidates": 1, "report": "created", "official_scores": 0,
               "unapproved_prediction_http": 409}


def _into(root, path):
    assert Path(path).is_absolute() and ".." not in Path(path).parts
    return root / str(path).lstrip("/")


def _regular_copy(source, target):
    source = Path(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise ValueError("A required file is absent.")
    shutil.copy2(source, target, follow_symlinks=True)


def _trusted_app_tree(repo, guest):
    # The workflow independently admits only its two reviewed code parents.
    for directory in APP_TREES:
        source = repo / directory
        if any(member.is_symlink() for member in source.rglob("*")):
            raise ValueError("Unexpected indirect source path.")
        shutil.copytree(source, guest / directory, ignore=IGNORED)
    for item in APP_FILES:
        path = repo / item
        if path.is_symlink():
            raise ValueError("Unexpected indirect fixture path.")
        _regular_copy(path, guest / item)
    # Copy only source helpers, not benchmark/sample inputs or arbitrary checkout files.
    for path in sorted((repo / "tests/local").glob("*.py")):
        if path.is_symlink():
            raise ValueError("Unexpected indirect fixture helper.")
        _regular_copy(path, guest / "tests/local" / path.name)


def _runtime(root):
    if sys.version_info[:2] != (3, 12) or sys.base_prefix == sys.prefix:
        raise ValueError("The locked smoke needs its own CPython 3.12 virtual environment.")
    base = Path(sys.base_prefix).resolve()
    venv_site = Path(sysconfig.get_path("purelib")).resolve()
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    reference = Path(sys.executable).resolve()
    if not venv_site.is_relative_to(Path(sys.prefix).resolve()) or not stdlib.is_relative_to(base):
        raise ValueError("Unexpected interpreter/package ownership.")
    _regular_copy(reference, _into(root, reference))
    shutil.copytree(stdlib, _into(root, stdlib), ignore=IGNORED, symlinks=True)
    guest_site = ENV / "lib/python3.12/site-packages"
    shutil.copytree(venv_site, _into(root, guest_site), symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_distutils_hack",
                                                 "distutils-precedence.pth"))
    for directory in (stdlib, guest_site):
        if any(path.is_symlink() for path in _into(root, directory).rglob("*")):
            raise ValueError("Unexpected indirect interpreter/package file.")
    bin_dir = _into(root, ENV / "bin")
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").symlink_to(str(reference))
    _into(root, ENV / "pyvenv.cfg").write_text(
        f"home = {reference.parent}\ninclude-system-site-packages = false\nversion = {sys.version.split()[0]}\n",
        encoding="ascii",
    )
    for filename in SYSTEM_EXECUTABLES:
        _regular_copy(filename, _into(root, filename))
    dynamic_loader = Path("/usr/lib64/ld-linux-x86-64.so.2")
    if not dynamic_loader.is_file():
        raise ValueError("This fixture targets the stock x86-64 GNU loader.")
    _regular_copy(dynamic_loader, _into(root, dynamic_loader.resolve()))
    if dynamic_loader.is_symlink():
        _into(root, dynamic_loader).parent.mkdir(parents=True, exist_ok=True)
        _into(root, dynamic_loader).symlink_to(os.readlink(dynamic_loader))
    for relative, target in (("bin", "usr/bin"), ("lib", "usr/lib"), ("lib64", "usr/lib64")):
        (root / relative).symlink_to(target)
    for path in ("usr/local/lib", "usr/share/zoneinfo"):
        (root / path).mkdir(parents=True, exist_ok=True)
    native_files = [reference, *map(Path, SYSTEM_EXECUTABLES)]
    for directory in (stdlib / "lib-dynload", venv_site):
        # Query entrypoint extensions with their original wheel RPATH. A
        # standalone vendored lib has no parent extension RPATH; checking
        # it independently can falsely diagnose its sibling as unavailable.
        native_files += [path for path in directory.rglob("*.so") if path.is_file()
                         and not path.is_symlink() and not any(
                             part.endswith(".libs") for part in path.relative_to(directory).parts[:-1])]
    copied = set()
    for f in native_files:
        # Only inspect installed signed system binaries and locked environment wheel files.
        proc = subprocess.run(["ldd", str(f)], capture_output=True, text=True, check=False)
        if "not found" in proc.stdout:
            raise RuntimeError(f"An installed fixture ELF is missing its linked dependency: {f.name}")
        for name in re.findall(r"=>\s+(/[^\s]+)", proc.stdout):
            file = Path(name)
            physical = file.resolve()
            if file.is_relative_to(venv_site) or physical.is_relative_to(venv_site):
                continue
            real = file.parent.resolve() / file.name
            if real not in copied:
                _regular_copy(physical, _into(root, real))
                copied.add(real)


INIT = """#!/bin/sh
export PATH=/usr/bin
busybox mkdir /next
busybox mount -t tmpfs -o size=1500m tmpfs /next || exec busybox poweroff -f
busybox cp -a /usr /etc /opt /tmp /home /root /bin /lib /lib64 /work /run-fixture /next/ || exec busybox poweroff -f
busybox mkdir -p /next/proc /next/sys /next/dev
exec busybox switch_root /next /run-fixture
"""

RUN = """#!/bin/sh
export PATH=/usr/bin
export HOME=/home/fixture
export PYTHONPATH=/work/automl/src:/work/automl/tests/local
export PYTHONDONTWRITEBYTECODE=1 HARNESS_KITCHEN_BACKEND=linux_bwrap
export HARNESS_KITCHEN_PYTHON=/opt/automl-fixture/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HARNESS_WORKER_THREADS=1
busybox mount -t proc proc /proc
busybox mount -t sysfs sysfs /sys
busybox mount -t devtmpfs devtmpfs /dev
busybox mkdir /dev/shm
busybox mount -t tmpfs -o mode=1777,nosuid,nodev tmpfs /dev/shm
busybox chown 1000:1000 /home/fixture
cd /work/automl
busybox su -p -s /bin/sh fixture -c 'test "$(busybox id -u)" = 1000 && old="$(busybox readlink /proc/self/ns/net)" &&
    new="$(/usr/bin/bwrap --unshare-all --unshare-user --unshare-net --disable-userns --cap-drop ALL --clearenv --proc /proc --dev /dev --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 -- /usr/bin/busybox readlink /proc/self/ns/net)" &&
    test -n "$new" && test "$old" != "$new"'
guard=$?
echo "AUTOML_GUEST_GUARD=$guard"
if [ "$guard" -ne 0 ]; then busybox poweroff -f; fi
busybox su -p -s /bin/sh fixture -c 'test "$(busybox id -u)" = 1000 && /opt/automl-fixture/bin/python -B -u tests/qa/studio_cloud_first_run_probe.py'
fit=$?
echo "AUTOML_GUEST_STUDIO=$fit"
busybox poweroff -f
"""


def _pack_tree(root, output):
    def entry(out, path, name, inode):
        info = path.lstat()
        target = os.fsencode(os.readlink(path)) if stat.S_ISLNK(info.st_mode) else None
        size = len(target) if target is not None else info.st_size if stat.S_ISREG(info.st_mode) else 0
        filename = os.fsencode(name) + b"\0"
        fields = (inode, info.st_mode, 0, 0, 1, 0, size, 0, 0, 0, 0, len(filename), 0)
        header = ("070701" + "".join(f"{v:08x}" for v in fields)).encode("ascii")
        out.write(header)
        out.write(filename)
        out.write(b"\0" * (-(len(header) + len(filename)) % 4))
        if target is not None:
            out.write(target)
        elif size:
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, out)
        out.write(b"\0" * (-size % 4))

    with output.open("xb") as target, subprocess.Popen(
        ["zstd", "-1", "-q", "-c"], stdin=subprocess.PIPE, stdout=target,
    ) as process:
        for number, item in enumerate(sorted(root.rglob("*")), 1):
            entry(process.stdin, item, item.relative_to(root).as_posix(), number)
        entry(process.stdin, root, "TRAILER!!!", number + 1)
        process.stdin.close()
        if process.wait() != 0:
            raise ValueError("Guest image compression failed.")


def build(busybox, output):
    with tempfile.TemporaryDirectory(prefix="studio-guest-root-") as directory:
        g = Path(directory)
        _runtime(g)
        _trusted_app_tree(Path.cwd(), _into(g, APP))
        _regular_copy(busybox, g / "usr/bin/busybox")
        (g / "usr/bin/sh").symlink_to("busybox")
        for p in ("etc", "tmp", "root", "home/fixture", "proc", "sys", "dev"):
            (g / p).mkdir(parents=True, exist_ok=True)
        (g / "tmp").chmod(0o1777)
        (g / "etc/passwd").write_text("root:x:0:0:root:/root:/bin/sh\nfixture:x:1000:1000:fixture:/home/fixture:/bin/sh\n")
        (g / "etc/group").write_text("root:x:0:\nfixture:x:1000:\n")
        for path, text in (("init", INIT), ("run-fixture", RUN)):
            (g / path).write_text(text)
            (g / path).chmod(0o755)
        _pack_tree(g, output)
    with output.open("rb") as f:
        print("Invented-only initramfs SHA-256", hashlib.file_digest(f, "sha256").hexdigest())


def verify(serial):
    import json

    if serial.stat().st_size > 1_048_576:
        raise SystemExit("Unexpected synthetic guest serial size.")
    lines = serial.read_text(encoding="utf-8", errors="replace").splitlines()
    if [x for x in lines if x.startswith("AUTOML_GUEST_GUARD=")] != ["AUTOML_GUEST_GUARD=0"]:
        raise SystemExit("Guest did not verify actual unprivileged Bubblewrap namespaces.")
    if [x for x in lines if x.startswith("AUTOML_GUEST_STUDIO=")] != ["AUTOML_GUEST_STUDIO=0"]:
        raise SystemExit("Guest Studio did not finish; no fit accepted.")
    payloads = [json.loads(line) for line in lines if line.startswith('{"scope": "invented-only"')]
    if payloads != [FIT_RECEIPT]:
        raise SystemExit("No exact single synthetic fit receipt was emitted.")
    print(json.dumps(FIT_RECEIPT, sort_keys=True))
    print("Synthetic-only serial receipt SHA-256", hashlib.sha256(serial.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    build_args = sub.add_parser("build")
    build_args.add_argument("busybox", type=Path)
    build_args.add_argument("output", type=Path)
    verify_args = sub.add_parser("verify")
    verify_args.add_argument("serial", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.busybox, args.output)
    else:
        verify(args.serial)


if __name__ == "__main__":
    main()
