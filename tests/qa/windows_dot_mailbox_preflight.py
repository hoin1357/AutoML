"""Windows-only QA for fresh synthetic mailbox ACLs. Not an application permission check."""

import argparse
import ctypes as C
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
_STAGES = (
    "python-started", "fixture-replaced", "native-bound", "volume-checked",
    "token-observed", *(f"{key}-observed" for key in _POSITIONS), "acl-verified", "fixture-cleaned",
)
_ACL_TIMEOUT_S = 30
_DWORD, _PTR = C.c_uint32, C.c_void_p
_DWORD_P, _PTR_P = C.POINTER(_DWORD), C.POINTER(_PTR)


class _AceHeader(C.Structure):
    _fields_ = [("type", C.c_uint8), ("flags", C.c_uint8), ("size", C.c_uint16)]


class _AllowedAce(C.Structure):
    _fields_ = [("header", _AceHeader), ("mask", _DWORD), ("sid_start", _DWORD)]


class _AclSize(C.Structure):
    _fields_ = [("count", _DWORD), ("bytes_in_use", _DWORD), ("bytes_free", _DWORD)]


class _TokenUser(C.Structure):
    _fields_ = [("sid", _PTR), ("attributes", _DWORD)]


class _TokenOwner(C.Structure):
    _fields_ = [("sid", _PTR)]


class _WinObserver:
    """Read Windows security metadata from this QA process's fresh fixtures only."""

    def __init__(self):
        kernel = C.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)  # System32
        advapi = C.WinDLL("advapi32.dll", use_last_error=True, winmode=0x800)

        def bind(dll, name, result, *arguments):
            function = getattr(dll, name)
            function.restype = result
            function.argtypes = arguments
            return function

        bool32 = C.c_int32
        wide = C.c_wchar_p
        self.current_process = bind(kernel, "GetCurrentProcess", _PTR)
        self.close_handle = bind(kernel, "CloseHandle", bool32, _PTR)
        self.local_free = bind(kernel, "LocalFree", _PTR, _PTR)
        self.drive_type = bind(kernel, "GetDriveTypeW", _DWORD, wide)
        self.volume_info = bind(kernel, "GetVolumeInformationW", bool32,
                                wide, wide, _DWORD, _DWORD_P, _DWORD_P, _DWORD_P, wide, _DWORD)
        self.open_token = bind(advapi, "OpenProcessToken", bool32, _PTR, _DWORD, _PTR_P)
        self.token_info = bind(advapi, "GetTokenInformation", bool32, _PTR, _DWORD, _PTR, _DWORD, _DWORD_P)
        self.named_info = bind(advapi, "GetNamedSecurityInfoW", _DWORD,
                               wide, _DWORD, _DWORD, _PTR_P, _PTR_P, _PTR_P, _PTR_P, _PTR_P)
        self.sd_control = bind(advapi, "GetSecurityDescriptorControl", bool32,
                               _PTR, C.POINTER(C.c_uint16), _DWORD_P)
        self.acl_info = bind(advapi, "GetAclInformation", bool32, _PTR, _PTR, _DWORD, _DWORD)
        self.get_ace = bind(advapi, "GetAce", bool32, _PTR, _DWORD, _PTR_P)
        self.valid_sid = bind(advapi, "IsValidSid", bool32, _PTR)
        self.sid_string = bind(advapi, "ConvertSidToStringSidW", bool32, _PTR, _PTR_P)

    def read_volume(self, root):
        kind = self.drive_type(root)
        fs = C.create_unicode_buffer(16)
        if kind != 3 or not self.volume_info(root, None, 0, None, None, None, fs, len(fs)) or fs.value != "NTFS":
            raise ValueError("A local fixed NTFS volume is required.")
        return kind, fs.value

    def _read_sid(self, address):
        if not address or not self.valid_sid(address):
            raise ValueError("Missing or invalid SID.")
        text = _PTR()
        if not self.sid_string(address, C.byref(text)) or not text.value:
            raise OSError("ConvertSidToStringSidW failed.")
        try:
            return C.wstring_at(text.value)
        finally:
            self.local_free(text)

    def _read_token_sid(self, kind, structure):
        token, length = _PTR(), _DWORD()
        if not self.open_token(self.current_process(), 0x8, C.byref(token)):  # TOKEN_QUERY
            raise OSError("OpenProcessToken failed.")
        try:
            if (self.token_info(token, kind, None, 0, C.byref(length)) or C.get_last_error() != 122
                    or not C.sizeof(structure) <= length.value <= 4096):
                raise OSError("GetTokenInformation size failed.")
            size = length.value
            buffer = C.create_string_buffer(size)
            if (not self.token_info(token, kind, buffer, size, C.byref(length))
                    or not C.sizeof(structure) <= length.value <= size):
                raise OSError("GetTokenInformation failed.")
            return self._read_sid(structure.from_buffer(buffer).sid)
        finally:
            self.close_handle(token)

    def read_token_user(self):
        return self._read_token_sid(1, _TokenUser)

    def read_token_default_owner(self):
        # Diagnostic only. TokenOwner never substitutes for TokenUser.
        return self._read_token_sid(4, _TokenOwner)

    def _read_aces(self, acl):
        info = _AclSize()
        if not self.acl_info(acl, C.byref(info), C.sizeof(info), 2):  # AclSizeInformation
            raise OSError("GetAclInformation failed.")
        if not 0 < info.count <= 32 or not 8 <= info.bytes_in_use <= 65535:
            raise ValueError("Unexpected ACL size.")
        result = []
        start = acl.value + 8  # sizeof(ACL) in the Win32 ABI
        end = acl.value + info.bytes_in_use
        sid_offset = _AllowedAce.sid_start.offset
        for index in range(info.count):
            entry = _PTR()
            if (not self.get_ace(acl, index, C.byref(entry)) or not entry.value
                    or not start <= entry.value <= end - C.sizeof(_AceHeader)):
                raise ValueError("Invalid ACE pointer.")
            header = _AceHeader.from_address(entry.value)
            if header.type != 0 or not sid_offset + 8 <= header.size <= end - entry.value:
                raise ValueError("Expected a bounded ACCESS_ALLOWED_ACE.")
            sid = entry.value + sid_offset
            # A SID's 8-byte header carries the number of 4-byte sub-authorities.
            count = C.c_uint8.from_address(sid + 1).value
            if not 0 < count <= 15 or 8 + 4 * count > header.size - sid_offset:
                raise ValueError("Invalid ACE SID length.")
            ace = _AllowedAce.from_address(entry.value)
            result.append({"sid": self._read_sid(sid), "type": header.type, "flags": header.flags, "mask": ace.mask})
        return result

    def read_object(self, path):
        attrs = path.lstat().st_file_attributes
        owner, acl, sd = _PTR(), _PTR(), _PTR()
        # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION.
        # This pathname query is for the QA process's newly created files, not
        # a production file-handle or time-of-check protection.
        status = self.named_info(str(path), 1, 5, C.byref(owner), None, C.byref(acl), None, C.byref(sd))
        try:
            if status or not sd.value or not owner.value or not acl.value:
                raise OSError("Could not obtain a present descriptor, owner and DACL.")
            control, revision = C.c_uint16(), _DWORD()
            if not self.sd_control(sd, C.byref(control), C.byref(revision)) or not control.value & _PRESENT:
                raise OSError("Could not obtain DACL control.")
            return {"attrs": attrs, "control": control.value, "owner": self._read_sid(owner.value),
                    "aces": self._read_aces(acl)}
        finally:
            if sd.value:
                self.local_free(sd)


def _stage(name):
    print(f"stage:{name}", flush=True)


_OBJECT_REJECTIONS = (
    "owner-mismatch", "owner-default-token", "attributes", "dacl-control", "dacl-entries",
    "ace-type", "ace-mask", "ace-trustee", "ace-duplicate", "ace-inheritance", "owner-grant",
)
_REJECTION_TAGS = {
    **{f"reject:fixture:{reason}".encode("ascii"): f"fixture:{reason}"
       for reason in ("token-user", "fixed-ntfs", "object-set")},
    **{f"reject:{key}:{reason}".encode("ascii"): f"{key}:{reason}"
       for key in _POSITIONS for reason in _OBJECT_REJECTIONS},
}
_LAST_OBSERVATION = _STAGES.index("mailbox_record-observed") + 1


class _AclRejection(ValueError):
    def __init__(self, scope, reason):
        super().__init__("Synthetic NTFS policy rejected the observation.")
        self.scope, self.reason = scope, reason


def _transcript(output):
    """Accept only a known prefix followed by at most one allowlisted rejection."""
    wire = tuple((output or b"").splitlines())
    expected = tuple(f"stage:{name}".encode("ascii") for name in _STAGES)
    for index, line in enumerate(wire):
        if index >= len(expected) or line != expected[index]:
            tag = _REJECTION_TAGS.get(line)
            if tag and index == _LAST_OBSERVATION and index == len(wire) - 1:
                return index, True, tag
            return index, False, None
    return len(wire), True, None


def verify_observation(value):
    """Recognize the narrow expected fixture; never grant runtime permissions."""
    user = value.get("token_user")
    entries = value.get("entries")
    if not isinstance(user, str) or not user.startswith("S-1-") or user in {"S-1-5-18", "S-1-5-32-544", "S-1-3-4"}:
        raise _AclRejection("fixture", "token-user")
    if value.get("file_system") != "NTFS" or value.get("drive_type") != 3:
        raise _AclRejection("fixture", "fixed-ntfs")
    if not isinstance(entries, dict) or set(entries) != _POSITIONS.keys():
        raise _AclRejection("fixture", "object-set")
    owner_grants = {user, "S-1-3-4"}  # CPython can install an Owner Rights ACE.
    allowed = owner_grants | {"S-1-5-18", "S-1-5-32-544"}
    for key, directory in _POSITIONS.items():
        item = entries[key]
        attrs, control, aces = item["attrs"], item["control"], item["aces"]
        if item["owner"] != user:
            raise _AclRejection(key, "owner-mismatch")
        if attrs & (0x400 | 0x1000 | 0x40000 | 0x400000) or bool(attrs & 16) != directory:
            raise _AclRejection(key, "attributes")
        if not control & _PRESENT or (directory and not control & _PROTECTED):
            raise _AclRejection(key, "dacl-control")
        if not isinstance(aces, list) or not aces:
            raise _AclRejection(key, "dacl-entries")
        seen = set()
        for a in aces:
            if a["type"] != 0:
                raise _AclRejection(key, "ace-type")
            if a["mask"] not in _FULL:
                raise _AclRejection(key, "ace-mask")
            if a["sid"] not in allowed:
                raise _AclRejection(key, "ace-trustee")
            if a["sid"] in seen:
                raise _AclRejection(key, "ace-duplicate")
            if a["flags"] not in ({_INHERIT} if directory else {0, _INHERITED}):
                raise _AclRejection(key, "ace-inheritance")
            seen.add(a["sid"])
        if not seen & owner_grants:
            raise _AclRejection(key, "owner-grant")
    return True


def _classify_rejection(error, observed, read_token_default_owner):
    scope, reason = error.scope, error.reason
    if reason == "owner-mismatch":
        try:
            if observed[scope]["owner"] == read_token_default_owner():
                reason = "owner-default-token"
        except (OSError, ValueError):
            pass  # An unavailable diagnostic can never override the original rejection.
    tag = f"reject:{scope}:{reason}"
    if tag.encode("ascii") not in _REJECTION_TAGS:
        raise ValueError("Unrecognized synthetic ACL verdict.")
    return tag


def _observe_synthetic_acl():
    _stage("python-started")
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
        _stage("fixture-replaced")
        observer = _WinObserver()
        _stage("native-bound")
        drive_type, file_system = observer.read_volume(temp.anchor)
        _stage("volume-checked")
        user = observer.read_token_user()
        _stage("token-observed")
        objects = {"run": probe, "mailbox": mailbox, "project": probe / "projects" / "draft",
                   "mailbox_record": record}
        entries = {}
        for key, path in objects.items():
            entries[key] = observer.read_object(path)
            _stage(f"{key}-observed")
        try:
            verify_observation({"token_user": user, "drive_type": drive_type, "file_system": file_system,
                                "entries": entries})
        except _AclRejection as error:
            print(_classify_rejection(error, entries, observer.read_token_default_owner), flush=True)
            raise
        _stage("acl-verified")
    _stage("fixture-cleaned")


def run_acl():
    system = Path(os.environ["SystemRoot"]) / "System32"
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP") if k in os.environ}
    env["PATH"] = str(system)
    command = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--probe", "_observe-acl"]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, shell=False, env=env, check=False,
                                timeout=_ACL_TIMEOUT_S)
        outcome = "ok" if result.returncode == 0 else "child-failed"
        progress, valid, rejection = _transcript(result.stdout)
    except subprocess.TimeoutExpired as exc:
        outcome = "timeout"
        progress, valid, rejection = _transcript(exc.output)
    last = _STAGES[progress - 1] if progress else "not-started"
    print(f"ACL probe: outcome={outcome}; observed={last}; transcript={'valid' if valid else 'invalid'}.", flush=True)
    if rejection:
        print(f"ACL rejection: {rejection}.", flush=True)
    if outcome != "ok" or not valid or rejection or progress != len(_STAGES):
        raise ValueError("The Win32 observation and verification did not complete.")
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
    parser.add_argument("--probe", choices=("acl", "guarded", "_observe-acl"), required=True)
    probe = parser.parse_args().probe
    if sys.platform != "win32":
        sys.exit("Not run: these probes require Windows.")
    try:
        if probe == "acl":
            run_acl()
        elif probe == "_observe-acl":
            _observe_synthetic_acl()
        elif not run_guarded():
            raise ValueError("Incomplete inventory.")
    except Exception as error:
        # Avoid logging temp paths, identities, access descriptors, child output,
        # environment variables, or directory contents into CI.
        sys.exit(f"FAIL: {probe} preflight ({type(error).__name__}).")


if __name__ == "__main__":
    main()
