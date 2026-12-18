"""Private synthetic measurement journal. Never perform training or an LLM call here."""
import json
import multiprocessing as mp
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from harness import studio_lifecycle as life, studio_worker as worker
from harness._artifact_io import json_bytes, sha256
from harness.contracts.common import canonical_sha256
from harness.studio_development_report_replay import AcceptedDevelopmentReport as Grant, DevelopmentReportReplay, SelectForReport
from harness.studio_observed_report_store import _publish_new

ID, OWNER, GEN = 'a'*32, 'b'*64, 'c'*32
EVIDENCE, REPORT = 'development-cv.evidence.v1.json', 'development-cv.report.v1.json'
# Fixture-only private ledger below is not live provider or executor attestation.
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX private project fixture')


def grant_and_snapshot():
    facts = {'proposal_sha256': 'e'*64, 'observations': [
        {'candidate_sha256': 'f'*64, 'fold_id': fold, 'train_rows': 3, 'validation_rows': 2,
         'metric_id': 'mae', 'value': val} for fold, val in [('a', 6.0), ('b', 3.5), ('c', 2.25)]]}
    raw = json_bytes(facts)
    selection = SelectForReport(action='report', ordinals=(2, 0), evidence_sha256=canonical_sha256({
        'contract': 'development-cv-measurements-v1', 'evidence': facts}))
    return Grant(cohort='isolated_synthetic', project_id=ID, generation=GEN, principal_sha256=OWNER,
                 build_sha256=life.resume_contract(), proposal_sha256='e'*64, executor_evidence_file_sha256=sha256(raw),
                 role_request_sha256='1'*64, role_response_sha256='2'*64, selection=selection,
                 accepted_action_sha256=canonical_sha256(selection.model_dump(mode='json'))), raw


def setup_project(tmp):
    p = tmp.resolve() / ID
    p.parent.chmod(0o700)
    p.mkdir(mode=0o700)
    grant, raw = grant_and_snapshot()
    life.save(p/'meta.json', {'id': ID, 'purpose': 'synthetic_development_cv_v1', 'principal_sha256': OWNER,
                              'generation': GEN, 'resume_contract': grant.build_sha256})
    life.register(p, os.getpid(), GEN)
    _publish_new(p/EVIDENCE, raw)
    return p, grant


def invoke(p, resolve):
    with (patch.object(worker, 'run_pipeline', side_effect=AssertionError('no pipeline')),
          patch.object(worker, '_transport', side_effect=AssertionError('no transport')),
          patch('harness.model_lab.development_cv.execute_development_cv', side_effect=AssertionError('no refit'))):
        return worker.run(p, {'generation': GEN}, _synthetic_development_report=DevelopmentReportReplay(resolve))


def reopened(path, sealed_grant, out):
    p = Path(path)
    life.register(p, os.getpid(), GEN)  # host registers relaunched worker independently
    out.put(invoke(p, lambda folder: Grant.model_validate_json(sealed_grant) if folder == p else None))


def test_fresh_process_reopens_same_bytes_without_refit_or_new_publication(tmp_path):
    p, grant = setup_project(tmp_path)
    raw = invoke(p, lambda folder: grant if folder == p else None)
    before = (p/REPORT).stat()
    assert [row['value'] for row in json.loads(raw)['observations']] == [2.25, 6.0]
    assert json.loads(raw)['official_evaluation'] is False
    assert b'3.5' not in raw and b'rank' not in raw and b'winner' not in raw
    ctx = mp.get_context('spawn'); out = ctx.Queue()
    child = ctx.Process(target=reopened, args=(str(p), grant.model_dump_json(), out)); child.start()
    child.join(25)
    if child.is_alive():
        child.terminate(); child.join(); pytest.fail('replay stalled')
    assert child.exitcode == 0 and out.get(timeout=2) == raw
    after = (p/REPORT).stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)


@pytest.mark.parametrize('change', ['no-receipt','build','principal','generation','tampered-evidence','action-digest',
                                   'selection-order','duplicate-index','invalid-index','unregistered-context','cancel'])
def test_requires_independent_grant_and_original_evidence(tmp_path, change):
    p,g = setup_project(tmp_path)
    if change == 'no-receipt': g=None
    elif change == 'tampered-evidence': (p/EVIDENCE).write_bytes((p/EVIDENCE).read_bytes().replace(b'3.5', b'4.5'))
    elif change == 'cancel': (p/'cancel').touch()
    elif change in ('selection-order','duplicate-index','invalid-index'):
        order = {'selection-order': (0,2), 'duplicate-index': (0,0), 'invalid-index': (7,)}[change]
        sel = g.selection.model_copy(update={'ordinals': order})
        g = g.model_copy(update={'selection': sel, 'accepted_action_sha256': g.accepted_action_sha256
                                 if change=='selection-order' else canonical_sha256(sel.model_dump(mode='json'))})
    elif change=='unregistered-context': (p/'worker.json').write_text('{}')
    else:
        field={'build':'build_sha256','principal':'principal_sha256','generation':'generation','action-digest':'accepted_action_sha256'}[change]
        g=g.model_copy(update={field:'9'*(32 if field=='generation' else 64)})
    with pytest.raises((PermissionError, ValueError)): invoke(p, lambda _:g)
    assert not (p/REPORT).exists()


@pytest.mark.parametrize('change', ['damaged','empty','orphan','different-receipt','symlink','corrupt-source','revoked'])
def test_restart_never_overwrites_or_returns_different_artifact(tmp_path, change):
    p,g=setup_project(tmp_path); raw=invoke(p, lambda _:g)
    if change=='damaged': (p/REPORT).write_bytes(raw.replace(b'2.25',b'0.25'))
    elif change=='empty': (p/REPORT).write_bytes(b'')
    elif change=='orphan': g=None
    elif change=='different-receipt': g=g.model_copy(update={'role_response_sha256': '7'*64})
    elif change=='symlink': (p/REPORT).unlink(); (p/REPORT).symlink_to(p/EVIDENCE)
    elif change=='corrupt-source': (p/EVIDENCE).write_bytes(b'{"observations":[]}')
    before=(p/REPORT).read_bytes(); n=0
    def lookup(_):
        nonlocal n
        n+=1
        return None if change=='revoked' and n>1 else g
    with pytest.raises((PermissionError, ValueError, OSError)): invoke(p, lookup)
    assert (p/REPORT).read_bytes()==before


def test_retain_existing_worker_result_never_grants_reporting_or_refits(tmp_path):
    from harness.studio_development_report_replay import SealedDevelopmentRun, retain_worker_result
    from harness.model_lab.development_cv import DevelopmentEvidence, DevelopmentFoldMeasurement

    p, g = setup_project(tmp_path)
    out = p/EVIDENCE
    content = json.loads(out.read_bytes())
    out.unlink()  # fresh synthetic project intentionally starts without a worker journal
    ev = DevelopmentEvidence(content['proposal_sha256'], tuple(DevelopmentFoldMeasurement(**r) for r in content['observations']))
    pin = SealedDevelopmentRun.model_validate(g.model_dump(include=set(SealedDevelopmentRun.model_fields)))
    with pytest.raises(PermissionError): retain_worker_result(p, ev, sealed_run=lambda _:None)
    bad=pin.model_copy(update={'executor_evidence_file_sha256':'1'*64})
    with pytest.raises(PermissionError): retain_worker_result(p, ev, sealed_run=lambda _:bad)
    assert not out.exists()
    assert retain_worker_result(p,ev,sealed_run=lambda _:pin) == g.executor_evidence_file_sha256
    st=out.stat()
    assert retain_worker_result(p,ev,sealed_run=lambda _:pin) == g.executor_evidence_file_sha256
    assert (st.st_ino,st.st_mtime_ns) == (out.stat().st_ino,out.stat().st_mtime_ns)
    with pytest.raises(PermissionError): invoke(p, lambda _:None)
    assert not (p/REPORT).exists()
    assert json.loads(invoke(p,lambda _:g))['observations']==[content['observations'][i] for i in (2,0)]
