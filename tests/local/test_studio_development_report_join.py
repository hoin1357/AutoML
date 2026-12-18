"""App-authored report role/TXT-agnostic private JSON join. Scripted replies only."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from time import monotonic, sleep

import pytest

from harness import studio_worker
from harness._artifact_io import json_bytes, sha256
from harness.broker import dot_assisted_transport as relay
from harness.model_lab import kitchen
from harness.studio_development_report_replay import DevelopmentReportReplay, SealedDevelopmentRun, retain_worker_result
from harness.studio_development_report_role import ReportWireWitness, request_report_selection
from test_studio_development_cv_join import _assert_cv, _issue, _private, _proposal, _replay_double, _run


class _LocalFixtureWitness:
    """Synthetic fixture relay only; never actual provider or customer approval."""
    value = None

    def __call__(self, _):
        return self.value


def _report_reply(project, mailbox, pin, proof, *, action='report', case='valid'):
    wire = _LocalFixtureWitness()
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(request_report_selection, project, mailbox,
                              sealed_run=lambda scope: pin if scope == project else None,
                              wire_witness=wire, max_seconds=25)
        end = monotonic() + 12
        pending = None
        while monotonic() < end and not running.done():
            if (mailbox/'run.json').is_file():
                pending = relay.pending(mailbox)
                if pending:
                    break
            sleep(.03)
        if running.done():
            return running.result()
        assert pending is not None and pending['role'] == 'development_cv_report'
        raw, request_sha = relay.claim_envelope(mailbox, pending['ticket'])
        request = json.loads(raw)
        user = json.loads(request['messages'][1][1])
        assert set(user) == {'scope', 'attempt', 'observations'}
        assert [item['value'] for item in user['observations']] == [row.value for row in proof.observations]
        assert all(set(item) == {'ordinal','candidate','metric','value'} for item in user['observations'])
        assert all(forbidden.encode() not in raw for forbidden in (
            'proposal_sha256', 'source_sha256', 'view_sha256', proof.proposal_sha256, str(project),
            *(item.candidate_sha256 for item in proof.observations),
        ))
        attempt = user['attempt'] if case != 'stale-attempt' else '0'*32
        ordinals = {'bad-range': [12], 'duplicate': [2,2]}.get(case, [3, 0])
        response = json_bytes({'attempt': attempt, 'action': action, 'ordinals': ordinals if action == 'report' else None})
        wire.value = ReportWireWitness(pending['ticket'], raw, request_sha, sha256(response))
        if case == 'bad-reply-witness':
            wire.value = replace(wire.value, response_sha256='f'*64)
        elif case in ('bad-request-witness', 'wrong-ticket-field', 'wrong-ticket', 'wrong-expiry', 'wrong-cap', 'extra'):
            if case == 'wrong-ticket':
                wire.value = replace(wire.value, ticket='a'*32)
            else:
                key, val = {'bad-request-witness': ('role', 'development_cv_preview'),
                    'wrong-ticket-field': ('ticket', 'a'*32), 'wrong-expiry': ('expires_at', 0.5),
                    'wrong-cap': ('requested_max_output_tokens', 4096), 'extra': ('other', 'unexpected')}[case]
                request[key] = val
                switched = json_bytes(request)
                wire.value = replace(wire.value, request=switched, request_sha256=sha256(switched))
        elif case == 'tampered-journal':
            # An independently retained original hash must reject mutation even if the chosen rows stay unchanged.
            ev = project/'development-cv.evidence.v1.json'
            altered = ev.read_bytes(); item = json.loads(altered); item['observations'][1]['value'] = 9.25
            ev.write_bytes(json_bytes(item))
        relay.submit(mailbox, pending['ticket'], request_sha, response)
        result = running.result(timeout=10)
    terminal = relay._read_json(mailbox/pending['ticket']/'terminal.json')
    assert terminal['request_sha256'] == request_sha and terminal['response_sha256'] == sha256(response)
    assert terminal['provider_verified'] is False and terminal['actual_model'] is None
    assert relay._read_json(mailbox/'run.json')['calls'] == 1
    return result


def _case(tmp_path):
    # Windows native test needs an explicitly private parent before the app's helpers can pin it.
    root = _private(tmp_path.resolve()/'isolated')
    project, generation, binding, proposed = _proposal(root)
    job = _issue(project, generation, binding, proposed)
    proof = _run(project, generation, job)
    _assert_cv(project, job, proof)
    pin = SealedDevelopmentRun(project_id=project.name, principal_sha256=job.principal_sha256,
        proposal_sha256=proof.proposal_sha256, generation=generation, build_sha256=binding.build_sha256,
        executor_evidence_file_sha256=sha256(json_bytes(asdict(proof))), cohort='isolated_synthetic')
    retain_worker_result(project, proof, sealed_run=lambda scope: pin if scope == project else None)
    report_mailbox = _private(root/'report')
    return project, job, pin, proof, report_mailbox


def _join(project, job, pin, proof, mailbox):
    grant = _report_reply(project, mailbox, pin, proof)
    assert grant.selection.ordinals == (3, 0)
    assert not (project/'development-cv.report.v1.json').exists(), 'A reply does not publish on arrival.'
    replay = DevelopmentReportReplay(lambda scope: grant if scope == project else None)
    settings = {'generation': pin.generation}
    raw = studio_worker.run(project, settings, _synthetic_development_report=replay)
    saved = project/'development-cv.report.v1.json'
    first = saved.stat()
    assert studio_worker.run(project, settings, _synthetic_development_report=replay) == raw == saved.read_bytes()
    assert (saved.stat().st_ino, saved.stat().st_mtime_ns) == (first.st_ino, first.st_mtime_ns)
    output = json.loads(raw)
    assert output['observations'] == [asdict(proof.observations[i]) for i in (3, 0)]
    assert output['official_evaluation'] is output['prediction'] is output['model_exported'] is False
    assert job.host.consumed == 1


def test_report_crosses_real_mailbox_with_fixture_responses_and_preserved_order(tmp_path, monkeypatch):
    monkeypatch.setattr(kitchen, 'run_worker', _replay_double)
    case = _case(tmp_path)
    monkeypatch.setattr(kitchen, 'run_worker', lambda *_a, **_kw: pytest.fail('unexpected refit'))
    _join(*case)


@pytest.mark.parametrize('state', ['hold', 'stale-attempt', 'bad-range', 'duplicate', 'bad-reply-witness',
                                   'bad-request-witness', 'wrong-ticket-field', 'wrong-ticket', 'wrong-expiry',
                                   'wrong-cap', 'extra', 'tampered-journal', 'second-root'])
def test_no_report_without_current_exact_selection(tmp_path, monkeypatch, state):
    monkeypatch.setattr(kitchen, 'run_worker', _replay_double)
    project, job, pin, proof, mailbox = _case(tmp_path)
    if state == 'hold':
        assert _report_reply(project, mailbox, pin, proof, action='hold') is None
    elif state == 'second-root':
        assert _report_reply(project, mailbox, pin, proof, action='hold') is None
        new = _private(mailbox.with_name('second-mailbox'))
        with pytest.raises(PermissionError):
            request_report_selection(project, new, sealed_run=lambda _: pin, wire_witness=lambda _: None,
                                     max_seconds=1)
        assert not (new/'run.json').exists()
    else:
        with pytest.raises(PermissionError): _report_reply(project, mailbox, pin, proof, case=state)
    assert not (project/'development-cv.report.v1.json').exists() and job.host.consumed == 1


def genuine_windows_report_join(tmp_path):
    from harness.model_lab.runtime import select_backend

    assert os.name == 'nt' and select_backend() == 'windows_guarded'
    from harness.dot_windows_private import read_bytes, write_new_bytes

    immutable = _private(tmp_path.resolve()/'immutable')/'proof'
    write_new_bytes(immutable, b'first')
    with pytest.raises(FileExistsError):
        write_new_bytes(immutable, b'must-not-replace')
    assert read_bytes(immutable, limit=64) == b'first'
    _join(*_case(tmp_path))  # Native guarded worker, no patched backend or fitting transport.
