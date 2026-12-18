"""Windows-only QA for fresh synthetic mailbox ACLs. Not an application permission check."""

import argparse
import base64
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


_PRESENT, _PROTECTED = 4, 4096
_INHERIT, _INHERITED = 3, 16
_FULL = {0x1F01FF, 0x10000000}
_POSITIONS = {"run": True, "mailbox": True, "project": True, "mailbox_record": False}
_PS = r"""
$ErrorActionPreference = 'Stop'
$root = $env:AUTOML_QA_TEMP
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$drive = [System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($root))
$objects = @{
  run = $root
  mailbox = [System.IO.Path]::Combine($root,'mailbox')
  project = [System.IO.Path]::Combine($root,'projects','draft')
  mailbox_record = [System.IO.Path]::Combine($root,'mailbox','state.json')
}
$entries = @{}
foreach ($key in $objects.Keys) {
  $path = $objects[$key]
  $attrs = [int][System.IO.File]::GetAttributes($path)
  if ($attrs -band 16) {$a = [System.IO.Directory]::GetAccessControl($path)}
  else {$a = [System.IO.File]::GetAccessControl($path)}
  $raw = [System.Security.AccessControl.RawSecurityDescriptor]::new($a.GetSecurityDescriptorBinaryForm(), 0)
  $entries[$key] = @{
    owner = $raw.Owner.Value; attrs = $attrs; control = [int]$raw.ControlFlags
    aces = @(foreach ($ace in $raw.DiscretionaryAcl) {
      if ($null -eq $ace) {continue}
      @{sid = $ace.SecurityIdentifier.Value; type = [int]$ace.AceType;
        flags = [int]$ace.AceFlags; mask = [int]$ace.AccessMask}
    })
  }
}
@{token_user = $user; file_system = $drive.DriveFormat; drive_type = [int]$drive.DriveType; entries = $entries} |
  ConvertTo-Json -Depth 6 -Compress
"""


def verify_observation(value):
    """Recognize the narrow expected fixture; never grant runtime permissions."""
    user = value.get("token_user")
    entries = value.get("entries")
    if (not isinstance(user, str) or not user.startswith("S-1-") or user in {"S-1-5-18", "S-1-5-32-544", "S-1-3-4"}
            or value.get("file_system") != "NTFS" or value.get("drive_type") != 3
            or not isinstance(entries, dict) or set(entries) != _POSITIONS.keys()):
        raise ValueError("Expected a local NTFS synthetic workspace.")
    owner_grants = {user, "S-1-3-4"}  # CPython can install an Owner Rights ACE.
    allowed = owner_grants | {"S-1-5-18", "S-1-5-32-544"}
    for key, directory in _POSITIONS.items():
        item = entries[key]
        attrs, control, aces = item["attrs"], item["control"], item["aces"]
        if (item["owner"] != user or attrs & (0x400 | 0x1000 | 0x40000 | 0x400000) or bool(attrs & 16) != directory
                or not control & _PRESENT or (directory and not control & _PROTECTED)
                or not isinstance(aces, list) or not aces):
            raise ValueError("Unexpected owner, filesystem attributes, or absent ACL.")
        seen = set()
        for a in aces:
            flags = a["flags"]
            if (a["type"] != 0 or a["mask"] not in _FULL or a["sid"] not in allowed
                    or a["sid"] in seen or flags not in ({_INHERIT} if directory else {0, _INHERITED})):
                raise ValueError("Unexpected ACL entry.")
            seen.add(a["sid"])
        if not seen & owner_grants:
            raise ValueError("Missing owner grant.")
    return True


def run_acl():
    system = Path(os.environ["SystemRoot"]) / "System32"
    ps = system / "WindowsPowerShell/v1.0/powershell.exe"
    command = base64.b64encode(_PS.encode("utf-16-le")).decode("ascii")
    # Python's own temporary folder and four synthetic objects only. No account
    # credentials, provider prompts, or real project/data are read.
    with TemporaryDirectory(prefix="automl-dot-ntfs-qa-") as work:
        temp = Path(work)
        if temp.resolve() != temp or len(temp.anchor) != 3 or any(
            p.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT for p in (temp, *temp.parents)
        ):
            raise ValueError("QA temporary folder must be a direct local path.")
        # The production design creates the real run root with a protected DACL.
        # Do so independently; the intermediate Windows mkdir mode is not used.
        probe = temp / "protected"
        probe.mkdir(mode=0o700)
        (probe / "projects" / "draft").mkdir(mode=0o700, parents=True)
        mailbox = probe / "mailbox"
        mailbox.mkdir(mode=0o700)
        record = mailbox / "state.json"
        record.write_bytes(b'{"synthetic":"original"}')
        original = record.stat()
        payload = b'{"synthetic":"replacement"}'
        with NamedTemporaryFile(dir=mailbox, delete=False) as stream:
            stream.write(payload)
            temporary = Path(stream.name)
        expected = temporary.stat()
        os.replace(temporary, record)
        actual = record.stat()
        if (not original.st_ino or not expected.st_ino or os.path.samestat(original, actual)
                or not os.path.samestat(expected, actual) or temporary.exists()
                or record.read_bytes() != payload):
            raise ValueError("Unexpected result of synthetic file replacement.")
        env = {"SystemRoot": str(system.parent), "WINDIR": str(system.parent), "PATH": str(system),
               "AUTOML_QA_TEMP": str(probe), "TEMP": str(temp), "TMP": str(temp)}
        result = subprocess.run([str(ps), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
                                capture_output=True, shell=False, env=env, check=True, timeout=20)
        verify_observation(json.loads(result.stdout.decode("ascii")))
    print("PASS: four local NTFS owner/DACL objects, existing-record replacement and replacement ACL.")


def run_guarded():
    # The isolated driver imports only the exact checked-out public stock code.
    # The protected child imports only these fixed installed libraries, never a
    # supplied payload, user data, app credentials or candidate code.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from harness.model_lab._kitchen_sandbox import installed_runtime_modules, select_backend

    if select_backend() != "windows_guarded":
        raise ValueError("Expected the stock Windows guarded backend.")
    expected = ("numpy", "pandas", "sklearn")
    observed = installed_runtime_modules(expected)
    missing = [name for name in expected if name not in observed]
    if missing:
        print(f"Missing in guarded child: {', '.join(missing)}.", file=sys.stderr)
        return False
    if observed != expected:
        raise ValueError("Unexpected library inventory.")
    print("PASS: stock Windows guarded Job Object child imported numpy, pandas, sklearn.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=("acl", "guarded"), required=True)
    probe = parser.parse_args().probe
    if sys.platform != "win32":
        sys.exit("Not run: these probes require Windows.")
    try:
        if probe == "acl":
            run_acl()
        elif not run_guarded():
            raise ValueError("Incomplete inventory.")
    except Exception as error:
        # Avoid logging temp paths, identities, access descriptors, child output,
        # environment variables, or directory contents into CI.
        sys.exit(f"FAIL: {probe} preflight ({type(error).__name__}).")


if __name__ == "__main__":
    main()
