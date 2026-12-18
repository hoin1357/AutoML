"""Synthetic ABI and supervisor checks, not actual Windows qualification."""

import ctypes as C
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def probe():
    qa = Path(__file__).resolve().parents[1] / "qa"
    spec = importlib.util.spec_from_file_location("dot_windows_preflight", qa / "windows_dot_mailbox_preflight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_windows_preflight_observer_uses_correct_native_widths_and_bounds(probe):
    assert C.sizeof(probe._DWORD) == 4
    assert C.sizeof(probe._AceHeader) == 4
    assert C.sizeof(probe._AclSize) == 12
    assert probe._AllowedAce.sid_start.offset == 8
    memory = C.create_string_buffer(64)
    acl = probe._PTR(C.addressof(memory))
    ace_addr = acl.value + 8
    ace = probe._AllowedAce.from_address(ace_addr)
    ace.header.size, ace.header.flags, ace.mask = 20, 3, 0x1F01FF
    sid_addr = ace_addr + probe._AllowedAce.sid_start.offset
    C.c_uint8.from_address(sid_addr + 1).value = 1
    observer = object.__new__(probe._WinObserver)

    def acl_info(pointer, target, size, kind):
        assert pointer == acl and size == 12 and kind == 2
        info = C.cast(target, C.POINTER(probe._AclSize)).contents
        info.count, info.bytes_in_use = 1, 28
        return 1

    def get_ace(pointer, index, target):
        assert pointer == acl and index == 0
        C.cast(target, probe._PTR_P)[0] = ace_addr
        return 1

    def read_sid(address):
        assert address == sid_addr
        return "S-1-3-4"

    observer.acl_info, observer.get_ace, observer._read_sid = acl_info, get_ace, read_sid
    assert observer._read_aces(acl) == [{"sid": "S-1-3-4", "type": 0, "flags": 3, "mask": 0x1F01FF}]
    ace.header.size = 21
    with pytest.raises(ValueError, match="bounded ACCESS_ALLOWED_ACE"):
        observer._read_aces(acl)
    ace.header.size = 20
    C.c_uint8.from_address(sid_addr + 1).value = 2
    with pytest.raises(ValueError, match="SID length"):
        observer._read_aces(acl)


def test_windows_preflight_native_descriptor_releases_allocation_and_rejects_null_dacl(probe):
    observer = object.__new__(probe._WinObserver)
    fake_path = SimpleNamespace(lstat=lambda: SimpleNamespace(st_file_attributes=0x10))
    freed = []

    def named_info(_path, object_type, requested, owner, _group, dacl, _sacl, sd):
        assert (object_type, requested) == (1, 5)
        C.cast(owner, probe._PTR_P)[0] = 1
        C.cast(dacl, probe._PTR_P)[0] = 2
        C.cast(sd, probe._PTR_P)[0] = 3
        return 0

    def control(sd, out, _revision):
        assert sd.value == 3
        C.cast(out, C.POINTER(C.c_uint16))[0] = probe._PRESENT | probe._PROTECTED
        return 1

    observer.named_info, observer.sd_control = named_info, control
    observer.local_free = lambda pointer: freed.append(pointer.value)
    observer._read_sid = lambda _address: "S-1-5-21-1-2-3-1001"
    observer._read_aces = lambda pointer: [{"stub": pointer.value}]
    assert observer.read_object(fake_path) == {
        "owner": "S-1-5-21-1-2-3-1001", "control": 4100, "attrs": 16, "aces": [{"stub": 2}],
    }
    assert freed == [3]

    def null_dacl(path, object_type, requested, owner, group, dacl, sacl, sd):
        named_info(path, object_type, requested, owner, group, dacl, sacl, sd)
        C.cast(dacl, probe._PTR_P)[0] = None
        return 0

    observer.named_info = null_dacl
    with pytest.raises(OSError, match="present descriptor, owner and DACL"):
        observer.read_object(fake_path)
    assert freed == [3, 3]


@pytest.mark.parametrize("scenario", ("pass", "timeout", "partial", "failed", "unexpected"))
def test_windows_preflight_only_complete_clean_child_is_a_pass(probe, scenario, monkeypatch, capsys):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("QA_TEST_FORBIDDEN_VAR", "never-forward")
    rows = b"".join(f"stage:{stage}\n".encode("ascii") for stage in probe._STAGES)
    prefix = b"stage:python-started\nstage:fixture-replaced\n"

    def run(command, **kwargs):
        assert command[-2:] == ["--probe", "_observe-acl"]
        assert kwargs["timeout"] == 30 and not kwargs["shell"]
        assert "QA_TEST_FORBIDDEN_VAR" not in kwargs["env"]
        if scenario == "timeout":
            raise probe.subprocess.TimeoutExpired(command, 30, output=prefix)
        return SimpleNamespace(stdout={"partial": prefix, "unexpected": prefix + b"secret-output\n"}.get(scenario, rows),
                               returncode=int(scenario == "failed"))

    monkeypatch.setattr(probe.subprocess, "run", run)
    if scenario == "pass":
        probe.run_acl()
    else:
        with pytest.raises(ValueError):
            probe.run_acl()
    out = capsys.readouterr().out
    assert "secret-output" not in out
    assert ("PASS:" in out) == (scenario == "pass")
    if scenario in {"timeout", "partial", "unexpected"}:
        assert "observed=fixture-replaced" in out


def test_windows_preflight_reads_current_process_token_and_releases_it(probe, monkeypatch):
    observer = object.__new__(probe._WinObserver)
    fake_token = 48
    fake_sid = C.create_string_buffer(12)
    closed = []
    observer.current_process = lambda: -1
    monkeypatch.setattr(C, "get_last_error", lambda: 122, raising=False)

    def open_token(process, access, output):
        assert process == -1 and access == 0x8
        C.cast(output, probe._PTR_P)[0] = fake_token
        return 1

    def query(token, kind, buffer, size, required):
        assert token.value == fake_token and kind == 1
        expected = C.sizeof(probe._TokenUser)
        C.cast(required, probe._DWORD_P)[0] = expected
        if buffer is None:
            assert size == 0
            return 0
        assert size == expected
        probe._TokenUser.from_buffer(buffer).sid = C.addressof(fake_sid)
        return 1

    def read_sid(address):
        assert address == C.addressof(fake_sid)
        return "S-1-5-21-1-2-3-1001"

    observer.open_token, observer.token_info, observer._read_sid = open_token, query, read_sid
    observer.close_handle = lambda token: closed.append(token.value)
    assert observer.read_token_user() == "S-1-5-21-1-2-3-1001"
    assert closed == [fake_token]
    monkeypatch.setattr(C, "get_last_error", lambda: 5)
    with pytest.raises(OSError, match="size failed"):
        observer.read_token_user()
    assert closed == [fake_token, fake_token]


def _observation(probe):
    user = "S-1-5-21-1-2-3-1001"
    return {
        "token_user": user, "file_system": "NTFS", "drive_type": 3,
        "entries": {
            key: {"owner": user, "attrs": 16 if directory else 0, "control": 4100 if directory else 4,
                  "aces": [{"sid": "S-1-3-4", "type": 0, "flags": 3 if directory else 16, "mask": 0x1F01FF}]}
            for key, directory in probe._POSITIONS.items()
        },
    }


def test_windows_acl_default_token_owner_explains_but_never_approves(probe):
    observation = _observation(probe)
    assert probe.verify_observation(observation)
    alternate_owner = "S-1-5-32-544"
    observation["entries"]["run"]["owner"] = alternate_owner
    with pytest.raises(probe._AclRejection) as error:
        probe.verify_observation(observation)
    assert probe._classify_rejection(error.value, observation["entries"], lambda: alternate_owner) == (
        "reject:run:owner-default-token"
    )
    assert probe._classify_rejection(error.value, observation["entries"], lambda: observation["token_user"]) == (
        "reject:run:owner-mismatch"
    )

    def unavailable():
        raise OSError("data that must not be reported")

    assert probe._classify_rejection(error.value, observation["entries"], unavailable) == "reject:run:owner-mismatch"
    with pytest.raises(probe._AclRejection):
        probe.verify_observation(observation)


@pytest.mark.parametrize(
    ("key", "target", "field", "bad", "expected"),
    (
        ("mailbox", "object", "control", 4, "dacl-control"),
        ("mailbox_record", "ace", "flags", 3, "ace-inheritance"),
        ("mailbox_record", "ace", "mask", 1, "ace-mask"),
        ("project", "ace", "sid", "S-1-1-0", "ace-trustee"),
        ("run", "ace", "type", 1, "ace-type"),
        ("run", "object", "attrs", 0x410, "attributes"),
    ),
)
def test_windows_acl_policy_never_echoes_the_rejected_observation(probe, key, target, field, bad, expected):
    observation = _observation(probe)
    item = observation["entries"][key]
    (item if target == "object" else item["aces"][0])[field] = bad
    with pytest.raises(probe._AclRejection) as caught:
        probe.verify_observation(observation)
    assert (caught.value.scope, caught.value.reason) == (key, expected)


def test_windows_acl_duplicate_is_reported_without_using_default_owner(probe):
    v = _observation(probe)
    record = v["entries"]["mailbox_record"]
    record["aces"].append(record["aces"][0].copy())
    with pytest.raises(probe._AclRejection) as caught:
        probe.verify_observation(v)

    def unexpected():
        raise AssertionError("Default-owner check must be limited to owner failure.")

    assert probe._classify_rejection(caught.value, v["entries"], unexpected) == "reject:mailbox_record:ace-duplicate"


@pytest.mark.parametrize("exit_code", (0, 1))
def test_windows_acl_logged_reason_requires_complete_observation_and_remains_a_failure(probe, monkeypatch, capsys, exit_code):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    prefix = b"".join(f"stage:{stage}\n".encode("ascii") for stage in probe._STAGES[:probe._LAST_OBSERVATION])
    fixed = b"reject:run:owner-default-token\n"
    assert probe._transcript(prefix + fixed) == (probe._LAST_OBSERVATION, True, "run:owner-default-token")
    for invalid in [fixed, prefix + b"reject:run:raw-sensitive-data\n", prefix + fixed + b"unexpected\n"]:
        assert probe._transcript(invalid)[1:] == (False, None)

    monkeypatch.setattr(probe.subprocess, "run", lambda *_args, **_kwargs: SimpleNamespace(stdout=prefix + fixed,
                                                                                        returncode=exit_code))
    with pytest.raises(ValueError):
        probe.run_acl()
    logged = capsys.readouterr().out
    assert "ACL rejection: run:owner-default-token." in logged
    assert "PASS:" not in logged
