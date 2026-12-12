"""Worker thread budget defaults, overrides, and Linux command caching."""

import json
from types import SimpleNamespace

import pytest

from harness.model_lab.runtime import common, linux


pytestmark = pytest.mark.local_contract

MANAGED_THREAD_VARIABLES = (
    'MODEL_LAB_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
    'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMEXPR_MAX_THREADS',
)


@pytest.mark.parametrize('available,override,expected', [
    (None, None, 1), (3, None, 3), (16, None, 8), (16, 'invalid', 8),
    (16, '0', 1), (16, '-2', 1), (16, '12', 12), (16, '999', 16),
])
def test_worker_profiles_share_clamped_budget(monkeypatch, available, override, expected):
    monkeypatch.setattr(common.os, 'process_cpu_count', lambda: available, raising=False)
    monkeypatch.setenv('OMP_NUM_THREADS', '99')
    monkeypatch.delenv('HARNESS_WORKER_THREADS', raising=False)
    if override is not None:
        monkeypatch.setenv('HARNESS_WORKER_THREADS', override)

    for profile in (common.OFFICIAL_REPRODUCIBLE, common.SCREEN_FAST):
        assert common.worker_thread_environment(profile) == dict.fromkeys(MANAGED_THREAD_VARIABLES, str(expected))


def test_linux_worker_reconfigures_after_thread_override_changes(monkeypatch):
    monkeypatch.setattr(common.os, 'process_cpu_count', lambda: 8, raising=False)
    monkeypatch.setattr(linux, '_runtime', lambda: ((), '/usr/bin/python3'))
    monkeypatch.setattr(linux, 'worker_cpu_offset', lambda: 0)
    monkeypatch.setattr(linux.shutil, 'which', lambda name: '/usr/bin/bwrap')

    def run(command, *, stdout=None, **_options):
        if stdout is None:
            return SimpleNamespace(stdout=json.dumps(['/usr/bin/python3', '/usr/lib/python3', [], {'/usr/lib': None}]))
        environment = {command[index + 1]: command[index + 2]
                       for index, argument in enumerate(command) if argument == '--setenv'}
        stdout.write(environment['MODEL_LAB_NUM_THREADS'].encode('ascii'))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(linux.subprocess, 'run', run)
    linux._sandbox_command.cache_clear()
    try:
        monkeypatch.setenv('HARNESS_WORKER_THREADS', '2')
        assert linux.run_worker(b'', 1) == b'2'
        monkeypatch.setenv('HARNESS_WORKER_THREADS', '5')
        assert linux.run_worker(b'', 1) == b'5'
    finally:
        linux._sandbox_command.cache_clear()
