"""Fail-closed Win32 Job Object ownership for one Python worker."""

import ctypes
from ctypes import wintypes
import sys

from .common import SandboxError

JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
PROCESS_SET_INFORMATION = 0x0200
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
JobObjectExtendedLimitInformation = 9


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_ulonglong) for name in
                ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                 "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _kernel32():
    if sys.platform != "win32":
        raise SandboxError("Windows Job Objects require Windows.")
    kernel = ctypes.windll.kernel32
    for name, args, result in (
        ("CreateJobObjectW", [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
        ("SetInformationJobObject", [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
        ("AssignProcessToJobObject", [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
        ("TerminateJobObject", [wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ("OpenProcess", [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
        ("GetProcessAffinityMask", [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                    ctypes.POINTER(ctypes.c_size_t)], wintypes.BOOL),
        ("SetProcessAffinityMask", [wintypes.HANDLE, ctypes.c_size_t], wintypes.BOOL),
    ):
        function = getattr(kernel, name)
        function.argtypes, function.restype = args, result
    return kernel


class WindowsJob:
    def __init__(self, memory_limit_bytes=4 * 1024**3):
        if type(memory_limit_bytes) is not int or memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be a positive integer.")
        self.kernel = _kernel32()
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise SandboxError("CreateJobObjectW failed.")
        limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limits.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        )
        limits.BasicLimitInformation.ActiveProcessLimit = 1
        limits.ProcessMemoryLimit = limits.JobMemoryLimit = memory_limit_bytes
        if not self.kernel.SetInformationJobObject(
            self.handle, JobObjectExtendedLimitInformation, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            self.close()
            raise SandboxError("SetInformationJobObject failed.")

    def assign_pid(self, pid):
        # Windows venv python.exe can be a redirector. Assign the actual Python
        # worker that sent the trusted startup handshake, not that launcher.
        process = self.kernel.OpenProcess(0x0100 | 0x0001, False, pid)
        if not process:
            raise SandboxError("OpenProcess for Job Object assignment failed.")
        try:
            if not self.kernel.AssignProcessToJobObject(self.handle, process):
                raise SandboxError("AssignProcessToJobObject failed.")
        finally:
            self.kernel.CloseHandle(process)

    def limit_cpu_affinity(self, pid, cpu_limit, cpu_offset):
        process = self.kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_INFORMATION, False, pid)
        if not process:
            raise SandboxError("OpenProcess for kitchen CPU affinity failed.")
        try:
            process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
            if not self.kernel.GetProcessAffinityMask(process, ctypes.byref(process_mask), ctypes.byref(system_mask)):
                raise SandboxError("GetProcessAffinityMask failed.")
            available = process_mask.value
            # Preserve any tighter parent affinity and select only allowed CPUs.
            cpus = []
            while available:
                cpu = available & -available
                cpus.append(cpu)
                available ^= cpu
            if not cpus:
                raise SandboxError("The kitchen process has no available CPU affinity mask.")
            start = cpu_offset % len(cpus)
            ordered = cpus[start:] + cpus[:start]
            if not self.kernel.SetProcessAffinityMask(process, sum(ordered[:cpu_limit])):
                raise SandboxError("SetProcessAffinityMask failed.")
        finally:
            self.kernel.CloseHandle(process)

    def terminate(self):
        if self.handle and not self.kernel.TerminateJobObject(self.handle, 1):
            raise SandboxError("TerminateJobObject failed.")

    def close(self):
        if self.handle:
            handle, self.handle = self.handle, None
            if not self.kernel.CloseHandle(handle):
                raise SandboxError("CloseHandle for Job Object failed.")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        try:
            self.terminate()
        finally:
            self.close()
