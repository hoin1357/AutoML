"""Handle-based identity for approved local Windows Parquet files only."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import os

_READ_ATTRIBUTES = 0x00000080
_GENERIC_READ = 0x80000000
_SHARE_READ = 0x00000001
_SHARE_WRITE = 0x00000002
_SHARE_DELETE = 0x00000004
_OPEN_EXISTING = 3
_OPEN_REPARSE_POINT = 0x00200000
_FILE_TYPE_DISK = 1
_REPARSE = 0x00000400
_INVALID_HANDLE = ctypes.c_void_p(-1).value


class _Basic(ctypes.Structure):
    _fields_ = [("creation", ctypes.c_int64), ("access", ctypes.c_int64),
                ("write", ctypes.c_int64), ("change", ctypes.c_int64), ("attributes", ctypes.c_uint32)]


class _Standard(ctypes.Structure):
    _fields_ = [("allocation", ctypes.c_int64), ("size", ctypes.c_int64), ("links", ctypes.c_uint32),
                ("delete_pending", ctypes.c_ubyte), ("directory", ctypes.c_ubyte)]


class _FileId(ctypes.Structure):
    _fields_ = [("volume", ctypes.c_uint64), ("id", ctypes.c_ubyte * 16)]


@lru_cache(maxsize=1)
def _kernel():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword = ctypes.c_void_p, ctypes.c_uint32
    api.CreateFileW.argtypes = [ctypes.c_wchar_p, dword, dword, ctypes.c_void_p, dword, dword, handle]
    api.CreateFileW.restype = handle
    api.GetFileType.argtypes = [handle]
    api.GetFileType.restype = dword
    api.GetFileInformationByHandleEx.argtypes = [handle, ctypes.c_int, ctypes.c_void_p, dword]
    api.GetFileInformationByHandleEx.restype = ctypes.c_int
    api.CloseHandle.argtypes = [handle]
    api.CloseHandle.restype = ctypes.c_int
    return api


def _open(path, *, read):
    # The last component is never followed. The caller checks each ancestor.
    # Byte reads deny new concurrent writers/deletes; metadata handles only query attributes.
    access = _GENERIC_READ if read else _READ_ATTRIBUTES
    share = _SHARE_READ if read else _SHARE_READ | _SHARE_WRITE | _SHARE_DELETE
    handle = _kernel().CreateFileW(str(path), access, share, None, _OPEN_EXISTING, _OPEN_REPARSE_POINT, None)
    if handle is None or handle == _INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _information(handle, kind, result):
    if not _kernel().GetFileInformationByHandleEx(handle, kind, ctypes.byref(result), ctypes.sizeof(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def _identity(handle):
    if _kernel().GetFileType(handle) != _FILE_TYPE_DISK:
        raise OSError("Windows source is not a disk file.")
    basic = _information(handle, 0, _Basic())  # FileBasicInfo
    size = _information(handle, 1, _Standard())  # FileStandardInfo
    ident = _information(handle, 18, _FileId())  # FileIdInfo
    index = int.from_bytes(ident.id, "little")
    if (size.directory or size.delete_pending or basic.attributes & _REPARSE or size.size < 0
            or not ident.volume or not index or min(basic.creation, basic.write, basic.change) <= 0):
        raise OSError("Windows source identity is unavailable.")
    # Raw Windows timestamps use the same clock and resolution on all handles.
    return (int(ident.volume), index, int(size.size), int(basic.write), int(basic.creation), int(basic.change))


def path_identity(path):
    handle = _open(path, read=False)
    try:
        return _identity(handle)
    finally:
        _kernel().CloseHandle(handle)


def stream_identity(stream):
    import msvcrt
    return _identity(msvcrt.get_osfhandle(stream.fileno()))


@contextmanager
def open_read(path):
    import msvcrt
    handle = _open(path, read=True)
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _kernel().CloseHandle(handle)
        raise
    try:
        source = os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise
    with source:
        yield source
