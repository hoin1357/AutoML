"""Native private NTFS workspaces for the explicitly selected Dot-only runner.

No existing directory ACL is changed. Local administrators and the same
account are trusted; this is not isolation from either of them.
"""

from contextlib import ExitStack, contextmanager
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import re
from uuid import uuid4

from . import studio_win_file_identity as win
from ._artifact_io import _retry_windows_lock

_DWORD, _PTR = C.c_uint32, C.c_void_p
_BOOL = C.c_int32
_PD, _PP = C.POINTER(_DWORD), C.POINTER(_PTR)
_READ_CONTROL, _READ_ATTRIBUTES = 0x20000, 0x80
_OPEN_DIRECTORY_NOFOLLOW = 0x02000000 | 0x00200000
_UNTRUSTED_ATTR = 0x400 | 0x1000 | 0x40000 | 0x400000
_ALLOWED_FILE_ACCESS = 0x001F01FF
_USER_SID = re.compile(r"S-1-(?:[0-9]+-){1,16}[0-9]+\Z")


class _Attributes(C.Structure):
    _fields_ = [("length", _DWORD), ("descriptor", _PTR), ("inherit", _BOOL)]


class _AclSize(C.Structure):
    _fields_ = [("count", _DWORD), ("used", _DWORD), ("free", _DWORD)]


class _Ace(C.Structure):
    _fields_ = [("kind", C.c_uint8), ("flags", C.c_uint8), ("size", C.c_uint16),
                ("mask", _DWORD), ("sid_start", _DWORD)]


def _winerror():
    return OSError("The private Windows Dot workspace could not be verified.")


@lru_cache(maxsize=1)
def _api():
    kernel = C.WinDLL("kernel32.dll", use_last_error=True, winmode=0x800)
    acl = C.WinDLL("advapi32.dll", use_last_error=True, winmode=0x800)

    def bind(dll, name, restype, *args):
        f = getattr(dll, name)
        f.restype, f.argtypes = restype, args
        return f

    wide = C.c_wchar_p
    return dict(
        open=bind(kernel, "CreateFileW", _PTR, wide, _DWORD, _DWORD, _PTR, _DWORD, _DWORD, _PTR),
        mkdir=bind(kernel, "CreateDirectoryW", _BOOL, wide, C.POINTER(_Attributes)),
        close=bind(kernel, "CloseHandle", _BOOL, _PTR),
        free=bind(kernel, "LocalFree", _PTR, _PTR),
        drive=bind(kernel, "GetDriveTypeW", _DWORD, wide),
        volume=bind(kernel, "GetVolumeInformationW", _BOOL, wide, wide, _DWORD, _PD, _PD, _PD, wide, _DWORD),
        process=bind(kernel, "GetCurrentProcess", _PTR),
        token=bind(acl, "OpenProcessToken", _BOOL, _PTR, _DWORD, _PP),
        token_info=bind(acl, "GetTokenInformation", _BOOL, _PTR, _DWORD, _PTR, _DWORD, _PD),
        sid_string=bind(acl, "ConvertSidToStringSidW", _BOOL, _PTR, _PP),
        sid_valid=bind(acl, "IsValidSid", _BOOL, _PTR),
        to_sd=bind(acl, "ConvertStringSecurityDescriptorToSecurityDescriptorW", _BOOL, wide, _DWORD, _PP, _PD),
        get_sd=bind(acl, "GetSecurityInfo", _DWORD, _PTR, _DWORD, _DWORD, _PP, _PP, _PP, _PP, _PP),
        control=bind(acl, "GetSecurityDescriptorControl", _BOOL, _PTR, C.POINTER(C.c_uint16), _PD),
        acl_info=bind(acl, "GetAclInformation", _BOOL, _PTR, _PTR, _DWORD, _DWORD),
        get_ace=bind(acl, "GetAce", _BOOL, _PTR, _DWORD, _PP),
    )


def _sid(api, address):
    text = _PTR()
    if not address or not api["sid_valid"](address) or not api["sid_string"](address, C.byref(text)) or not text.value:
        raise _winerror()
    try:
        return C.wstring_at(text.value)
    finally:
        api["free"](text)


def current_user():
    api = _api()
    token, needed = _PTR(), _DWORD()
    if not api["token"](api["process"](), 8, C.byref(token)):
        raise _winerror()
    try:
        if (api["token_info"](token, 1, None, 0, C.byref(needed)) or C.get_last_error() != 122
                or not C.sizeof(_PTR) <= needed.value <= 4096):
            raise _winerror()
        size = needed.value
        data = C.create_string_buffer(size)
        if not api["token_info"](token, 1, data, size, C.byref(needed)) or not C.sizeof(_PTR) <= needed.value <= size:
            raise _winerror()
        user = _sid(api, _PTR.from_buffer(data).value)
        if not _USER_SID.fullmatch(user) or user in {"S-1-5-18", "S-1-5-19", "S-1-5-20", "S-1-5-32-544", "S-1-3-4"}:
            raise _winerror()
        return user
    finally:
        api["close"](token)


@contextmanager
def _security(user, *, directory):
    api = _api()
    inherit = "OICI" if directory else ""
    # The default token owner can be a group. Specify TokenUser, not TokenOwner.
    sddl = f"O:{user}D:P(A;{inherit};FA;;;{user})(A;{inherit};FA;;;SY)"
    sd = _PTR()
    if not api["to_sd"](sddl, 1, C.byref(sd), None) or not sd.value:
        raise _winerror()
    try:
        yield _Attributes(C.sizeof(_Attributes), sd, 0)
    finally:
        api["free"](sd)


def _validate_mask(aces, user, *, directory):
    wanted = {user, "S-1-5-18"}
    expected_flags = 3 if directory else 0
    if len(aces) != len(wanted) or any(
        typ != 0 or flags != expected_flags or mask != _ALLOWED_FILE_ACCESS for _, typ, flags, mask in aces
    ) or {sid for sid, _, _, _ in aces} != wanted:
        raise _winerror()


def _check_acl(handle, user, *, directory):
    api = _api()
    owner, acl, sd = _PTR(), _PTR(), _PTR()
    status = api["get_sd"](handle, 1, 5, C.byref(owner), None, C.byref(acl), None, C.byref(sd))
    try:
        if status or not sd.value or not acl.value or _sid(api, owner.value) != user:
            raise _winerror()
        control, rev = C.c_uint16(), _DWORD()
        if not api["control"](sd, C.byref(control), C.byref(rev)) or control.value & 0x1004 != 0x1004:
            raise _winerror()  # present and explicitly protected for both directories and files
        info = _AclSize()
        if (not api["acl_info"](acl, C.byref(info), C.sizeof(info), 2)
                or info.count != 2 or not 8 <= info.used <= 65535):
            raise _winerror()
        entries = []
        for index in range(info.count):
            address = _PTR()
            if (not api["get_ace"](acl, index, C.byref(address)) or not address.value
                    or not acl.value + 8 <= address.value <= acl.value + info.used - C.sizeof(_Ace)):
                raise _winerror()
            entry = _Ace.from_address(address.value)
            start = _Ace.sid_start.offset
            if entry.kind != 0 or not start + 8 <= entry.size <= acl.value + info.used - address.value:
                raise _winerror()
            sid = address.value + start
            subauthorities = C.c_uint8.from_address(sid + 1).value
            if not 0 < subauthorities <= 15 or start + 8 + 4 * subauthorities > entry.size:
                raise _winerror()
            entries.append((_sid(api, sid), entry.kind, entry.flags, entry.mask))
        _validate_mask(entries, user, directory=directory)
    finally:
        if sd.value:
            api["free"](sd)


def _check_file(handle, *, directory):
    if win._kernel().GetFileType(handle) != 1:
        raise _winerror()
    basic = win._information(handle, 0, win._Basic())
    standard = win._information(handle, 1, win._Standard())
    ident = win._information(handle, 18, win._FileId())
    if (bool(standard.directory) is not directory or standard.delete_pending
            or basic.attributes & _UNTRUSTED_ATTR or not ident.volume or not any(ident.id)
            or (not directory and standard.links != 1)):
        raise _winerror()
    return ident.volume, standard.size


def _local(path):
    path = Path(path)
    if (os.name != "nt" or not path.is_absolute() or len(path.anchor) != 3 or not path.anchor[0].isalpha()
            or path.anchor[1:] != ":\\" or len(path.parts) < 2 or ".." in path.parts
            or any(":" in part or part[-1:] in {".", " "} for part in path.parts[1:])):
        raise _winerror()
    api = _api()
    format_name = C.create_unicode_buffer(16)
    if (api["drive"](path.anchor) != 3
            or not api["volume"](path.anchor, None, 0, None, None, None, format_name, len(format_name))
            or format_name.value != "NTFS"):
        raise _winerror()
    return path


@contextmanager
def private_directory(path, *, create=False, parent_private=False):
    """Verify on each opened handle and prevent component write/delete replacement while in use."""
    path = _local(path)
    api, user = _api(), current_user()
    with ExitStack() as stack:
        volume = None
        for item in (*reversed(path.parents), path):
            if create and item == path:
                with _security(user, directory=True) as attr:
                    if not api["mkdir"](str(path), C.byref(attr)):
                        raise _winerror()
            handle = api["open"](str(item), _READ_CONTROL | _READ_ATTRIBUTES, 1, None,
                                 3, _OPEN_DIRECTORY_NOFOLLOW, None)
            if handle in {None, win._INVALID_HANDLE}:
                raise _winerror()
            stack.callback(api["close"], handle)
            current_volume, _ = _check_file(handle, directory=True)
            if volume is None:
                volume = current_volume
            elif current_volume != volume:
                raise _winerror()
            if item == path or (parent_private and item == path.parent):
                _check_acl(handle, user, directory=True)
        resolved = path.resolve(strict=True)
        if resolved != path:
            raise _winerror()
        yield resolved


@contextmanager
def _open_private_file(path, *, new=False, read=False):
    import msvcrt

    api, user = _api(), current_user()
    with ExitStack() as stack:
        security = C.byref(stack.enter_context(_security(user, directory=False))) if new else None
        access = _READ_CONTROL | _READ_ATTRIBUTES | (0x40000000 if new else 0x80000000 if read else 0)
        handle = api["open"](str(path), access, 1 if read else 3, security,
                             1 if new else 3, 0x00200000, None)
        if handle in {None, win._INVALID_HANDLE}:
            raise _winerror()
        try:
            _, size = _check_file(handle, directory=False)
            _check_acl(handle, user, directory=False)
            if not (new or read):
                yield None, size
                return
            fd = msvcrt.open_osfhandle(handle, os.O_BINARY | (os.O_WRONLY if new else os.O_RDONLY))
            handle = None  # The descriptor owns it.
            try:
                stream = os.fdopen(fd, "wb" if new else "rb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                yield stream, size
        finally:
            if handle is not None:
                api["close"](handle)


def read_bytes(path, *, limit):
    with _open_private_file(path, read=True) as (stream, size):
        if not 0 < size <= limit:
            raise ValueError("Invalid private Dot record size.")
        data = stream.read(limit + 1)
        if len(data) != size:
            raise _winerror()
        return data


def write_bytes(path, data):
    """Create the staging record with an explicit owner/DACL before publishing."""
    staging = path.with_name(".dot-" + uuid4().hex)
    created = False
    try:
        with _open_private_file(staging, new=True) as (stream, _):
            created = True
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # The directory was opened and pinned by the caller. Another SID
        # cannot introduce or modify a record. A same-SID process is trusted.
        if os.path.lexists(path):
            with _open_private_file(path):
                pass
        _retry_windows_lock(lambda: os.replace(staging, path), retries=12)
        created = False
        with _open_private_file(path):
            pass
    finally:
        if created:
            staging.unlink(missing_ok=True)


def write_new_bytes(path, data):
    """Publish a protected NTFS record atomically, without replacing any path."""
    if type(data) is not bytes or not data:
        raise ValueError("A private Dot record must contain bytes.")
    path = _local(path)
    with private_directory(path.parent):
        staging = path.with_name(".clarification-" + uuid4().hex)
        created = False
        try:
            # CREATE_NEW sets TokenUser and a protected user/SYSTEM DACL.
            # The stock opener verifies ACL, file type and link count on this
            # handle before any bytes are written or a target is published.
            with _open_private_file(staging, new=True) as (stream, _):
                created = True
                if stream.write(data) != len(data):
                    raise _winerror()
                stream.flush()
                os.fsync(stream.fileno())
            # A hard link preserves the verified file object and DACL. It
            # never replaces an existing name. Do not retry a failed link.
            os.link(staging, path)
        finally:
            if created:
                staging.unlink(missing_ok=True)
        # The stock reader requires one remaining link and the protected DACL.
        # Never erase the target if verification/cleanup failed: it may be a claim.
        if read_bytes(path, limit=len(data)) != data:
            raise _winerror()


@contextmanager
def pin_lock(path):
    if not os.path.lexists(path):
        # Two dispatcher processes may initialize at the same time. Only
        # CREATE_NEW is allowed; the losing caller still verifies the winner.
        try:
            with _open_private_file(path, new=True):
                pass
        except OSError:
            if not os.path.lexists(path):
                raise
    with _open_private_file(path):
        yield
