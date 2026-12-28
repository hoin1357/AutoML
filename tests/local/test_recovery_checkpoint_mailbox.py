"""Temporary, invented metadata only. No connector, historical store, provider or data."""
from dataclasses import replace
import json
from pathlib import Path
from threading import Event, Thread
import time

import pytest

from harness.recovery_checkpoint_mailbox import (
    RecoveryCheckpointMailbox, claim_checkpoint_request, confirm_checkpoint_readback, service_checkpoint_request,
)
from harness.recovery_epoch_guard import HistoricalExclusion, RecoveryEpochBinding, RecoveryEpochManifest
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.source_intake_reservation import ApprovedSource

M = RecoveryEpochManifest("2"*32, ("1"*32,), 1,
                         (HistoricalExclusion("old", "completed_report", ("old-alias",), ("9"*64,), "invented record"),))
B = RecoveryEpochBinding(M.epoch_id, M.sha256, "3"*32, "4"*32, "5"*32, "6"*32, "a"*64, "b"*64)
J = RecoveryCheckpointJournal(M.epoch_id, M.sha256, "c"*64)
A = ApprovedSource("synthetic:new", "synthetic:fixture", ("synthetic:alias",), "https://invented.invalid/meta", "d"*64, "e"*64)
PINS = dict(binding=B, expected_binding_sha256=B.sha256, manifest=M, expected_store_identity_sha256=J.store_identity_sha256)


class Store:
    def __init__(self):
        self.v, self.raw, self.cas = 13, J.bytes, 0

    def read(self):
        return self.v, self.raw

    def compare_and_swap(self, expected_version, data):
        self.cas += 1
        if self.v != expected_version:
            raise ValueError("conflict")
        self.v, self.raw = self.v+2, data
        return self.v


def gate(d, **kw):
    return RecoveryCheckpointMailbox(d, **(PINS | dict(initial_version=13, initial_journal_bytes=J.bytes,
             expected_initial_checkpoint_sha256=J.sha256, timeout_seconds=.8, poll_seconds=.001) | kw))


def request(d, v):
    return d / f"checkpoint-{B.epoch_id}-v{v}.request.json"


def waitfile(path):
    until = time.monotonic()+1
    while not path.is_file() and time.monotonic() < until:
        time.sleep(.001)
    assert path.is_file()
    return path


def begin(g, phase="source", source=A, hashes=()):
    successes, failures = [], []

    def run():
        try:
            successes.append(g.checkpoint(source=source, phase=phase, evidence_sha256="7"*64,
                                          observed_content_sha256=hashes))
        except Exception as exc:
            failures.append(exc)
    worker = Thread(target=run)
    worker.start()
    return worker, successes, failures


def finish(g, d, store, phase="source", hashes=()):
    path = request(d, g.current_version)
    t, ok, bad = begin(g, phase, hashes=hashes)
    service_checkpoint_request(waitfile(path), store=store, fixture_source=A, **PINS)
    t.join(2)
    assert not t.is_alive() and not bad and len(ok) == 1
    assert ok[0].phase == phase and ok[0].store_version == store.v
    assert ok[0].checkpoint_sha256 == g.journal.sha256 and g.journal.bytes == store.raw
    return path


def test_lifecycle_and_nonempty_pinned_restart(tmp_path):
    d = tmp_path/"mb"; s = Store(); g = gate(d)
    assert g.binding == B and g.manifest == M and g.expected_binding_sha256 == B.sha256
    assert g.expected_store_identity_sha256 == J.store_identity_sha256 and g.checkpoint_sha256 == J.sha256
    for p in ("source", "intake_committed", "confirmation", "confirmation_committed", "final", "final_committed", "completed"):
        finish(g, d, s, p, ("0"*64, "8"*64) if p == "intake_committed" else ())
    assert s.cas == 7
    j = RecoveryCheckpointJournal.read(s.raw)
    g2 = gate(tmp_path/"new", initial_version=s.v, initial_journal_bytes=s.raw, expected_initial_checkpoint_sha256=j.sha256)
    assert g2.initial_version == s.v and g2.expected_initial_checkpoint_sha256 == j.sha256
    for phase in ("source", "final", "completed", "closed"):
        with pytest.raises(ValueError):
            g2.checkpoint(source=A, phase=phase, evidence_sha256="a"*64)
    assert not list((tmp_path/"new").iterdir())


def test_wrong_source_order_history_type_or_exposure_no_request(tmp_path):
    d = tmp_path/"mb"; s = Store(); g = gate(d)
    for phase, src in (("final", A), ("source", replace(A, family="old")), ("source", object()),
                       ("source", replace(A, edition="https://invalid.invalid/foo?token=secret"))):
        with pytest.raises(ValueError): g.checkpoint(source=src, phase=phase, evidence_sha256="7"*64)
    assert not list(d.iterdir())
    finish(g, d, s)
    for phase, src, hashes in (("source", A, ()), ("source", replace(A, family="new-other"), ()),
                               ("intake_committed", replace(A, edition="other"), ("1"*64,)),
                               ("intake_committed", A, ("9"*64,)), ("intake_committed", A, ()),
                               ("confirmation", A, ()), ("closed", A, ("invalid",))):
        with pytest.raises(ValueError):
            g.checkpoint(source=src, phase=phase, evidence_sha256="7"*64, observed_content_sha256=hashes)
    finish(g, d, s, "closed")
    assert s.cas == 2 and g.journal.events[-1].phase == "closed"


@pytest.mark.parametrize('bad',['actual','unmarked','public_host','other_fixture'])
def test_generic_service_never_accepts_nonfixture_or_wrong_fixture_pin(tmp_path,bad):
    d=tmp_path/'mb'; s=Store(); g=gate(d); t,ok,bad_run=begin(g); p=waitfile(request(d,13))
    wrong=replace(A,edition='synthetic:different')
    if bad=='actual':wrong=replace(A,family='other',edition='other',aliases=(),locator='https://example.test/no-body')
    elif bad=='unmarked':wrong=replace(A,aliases=('unmarked',))
    elif bad=='public_host':wrong=replace(A,locator='https://example.test/no-body')
    with pytest.raises(ValueError):service_checkpoint_request(p,store=s,fixture_source=wrong,**PINS)
    assert s.cas==0 and not list(d.glob('*.response.json'))
    t.join(2)
    assert bad_run and not ok


@pytest.mark.parametrize("bad", [
    {"expected_binding_sha256": "0"*64}, {"expected_store_identity_sha256": "1"*64},
    {"expected_initial_checkpoint_sha256": "2"*64}, {"initial_version": True},
    {"initial_journal_bytes": J.bytes+b" "}, {"binding": replace(B, intake_id="1"*32)},
    {"poll_seconds": float("nan")}, {"timeout_seconds": float("inf")}, {"manifest": None},
])
def test_bad_startup_pins_or_wait(tmp_path, bad):
    with pytest.raises(ValueError): gate(tmp_path/"mb", **bad)
    assert not (tmp_path/"mb").exists()


@pytest.mark.parametrize("failure", ["pre", "uncertain", "wrong_bytes", "wrong_read_version", "no_readback", "bool_version"])
def test_bad_cas_burns_claim_no_permit_even_after_restart(tmp_path, failure):
    class Fail(Store):
        def compare_and_swap(self, v, data):
            if failure == "pre":
                self.cas += 1
                raise OSError("write state uncertain")
            new = super().compare_and_swap(v, data)
            if failure == "uncertain": raise OSError("state uncertain")
            return True if failure == "bool_version" else new

        def read(self):
            if self.cas and failure == "wrong_bytes": return self.v, J.bytes
            if self.cas and failure == "wrong_read_version": return self.v-1, self.raw
            if self.cas and failure == "no_readback": raise OSError("read refused")
            return super().read()
    d = tmp_path/"mb"; s = Fail(); cancel = Event(); g = gate(d, cancelled=cancel.is_set)
    t, ok, bad = begin(g)
    p = waitfile(request(d, s.v))
    with pytest.raises((ValueError, OSError)): service_checkpoint_request(p, store=s, fixture_source=A, **PINS)
    with pytest.raises((ValueError, OSError)): service_checkpoint_request(p, store=s, fixture_source=A, **PINS)
    cancel.set(); t.join(2)
    assert not ok and bad and s.cas == 1 and g.current_version == 13 and not list(d.glob("*.response.json"))
    with pytest.raises(ValueError, match="uncertain"):
        g.checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    with pytest.raises((OSError, ValueError)):
        gate(d).checkpoint(source=A, phase="source", evidence_sha256="7"*64)


def test_timeout_no_republish_prior_slot_or_accept_late_response(tmp_path):
    d = tmp_path/"mb"; g = gate(d, timeout_seconds=.013); s = Store()
    with pytest.raises(TimeoutError): g.checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    p = request(d, 13)
    with pytest.raises(ValueError, match="Abandoned"): service_checkpoint_request(p, store=s, fixture_source=A, **PINS)
    with pytest.raises(ValueError, match="uncertain"): g.checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    with pytest.raises(ValueError, match="Previously used"): gate(d).checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    assert s.cas == 0


def test_stage_operator_readback_and_refused_stale_version(tmp_path):
    d = tmp_path/"mb"; g = gate(d); s = Store(); t, ok, bad = begin(g); p = waitfile(request(d, 13))
    for kw in (dict(expected_binding_sha256="0"*64), dict(expected_store_identity_sha256="1"*64),
               dict(current_version=15), dict(current_journal_bytes=J.bytes+b" ")):
        with pytest.raises(ValueError):
            claim_checkpoint_request(p, **(PINS | dict(current_version=s.v, current_journal_bytes=s.raw) | kw))
    c = claim_checkpoint_request(p, **PINS, current_version=s.v, current_journal_bytes=s.raw)
    with pytest.raises(FileExistsError): claim_checkpoint_request(p, **PINS, current_version=s.v, current_journal_bytes=s.raw)
    v = s.compare_and_swap(c.expected_version, c.next_journal_bytes)
    vv, back = s.read()
    for kwargs in (dict(readback_version=True), dict(readback_version=v+1), dict(readback_journal_bytes=J.bytes)):
        with pytest.raises(ValueError):
            confirm_checkpoint_readback(c, **(dict(committed_version=v, readback_version=vv, readback_journal_bytes=back) | kwargs))
    confirm_checkpoint_readback(c, committed_version=v, readback_version=vv, readback_journal_bytes=back)
    t.join(2)
    assert ok and not bad
    with pytest.raises(FileExistsError): confirm_checkpoint_readback(c, committed_version=v, readback_version=vv, readback_journal_bytes=back)


@pytest.mark.parametrize("field", ["binding_sha256", "expected_version", "request_id", "next_event_sha256",
                                   "readback_version", "readback_checkpoint_sha256", "readback_journal_b64",
                                   "schema_version", "unexpected_field"])
def test_response_requires_exact_request_pins_and_readback(tmp_path, field):
    # Trusted fixture deliberately corrupts a *completed* response in a separate
    # mailbox before making it visible to the app. No renaming of live requests.
    real = tmp_path/"app"; fake = tmp_path/"fake"; fake.mkdir(mode=0o700)
    g = gate(real); s = Store(); t, ok, bad = begin(g); p = waitfile(request(real, 13))
    copy = fake/p.name; copy.write_bytes(p.read_bytes())
    ack = service_checkpoint_request(copy, store=s, fixture_source=A, **PINS)
    claim = next(fake.glob("*.claim")); (real/claim.name).write_bytes(claim.read_bytes())
    reply = json.loads(ack.read_bytes()); reply[field] = "invented-corrupt-field"
    (real/ack.name).write_bytes(json.dumps(reply, sort_keys=True, separators=(",", ":")).encode())
    t.join(2)
    assert bad and not ok and g.current_version == 13


def test_request_tamper_and_double_phase_before_publish(tmp_path):
    d = tmp_path/"mb"; g = gate(d); s = Store()
    t, ok, bad = begin(g); p = waitfile(request(d, 13))
    with pytest.raises(ValueError, match="in progress"): g.checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    other = tmp_path/"other"; other.mkdir(mode=0o700); fake = other/p.name
    for field, value in (("next_checkpoint_sha256","0"*64), ("next_journal_b64","ZmFrZQ=="),
                         ("expected_version", True), ("prior_checkpoint_sha256","7"*64), ("unexpected","raw")):
        body = json.loads(p.read_bytes()); body[field] = value
        fake.write_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())
        with pytest.raises(ValueError): service_checkpoint_request(fake, store=s, fixture_source=A, **PINS)
    assert s.cas == 0
    service_checkpoint_request(p, store=s, fixture_source=A, **PINS)
    t.join(2)
    assert ok and not bad


def test_untrusted_directory_and_pre_cancel(tmp_path):
    d = tmp_path/"open"; d.mkdir(mode=0o755); d.chmod(0o755)
    with pytest.raises(ValueError): gate(d)
    g = gate(tmp_path/"mb", cancelled=lambda: True)
    with pytest.raises(RuntimeError): g.checkpoint(source=A, phase="source", evidence_sha256="7"*64)
    assert not list((tmp_path/"mb").iterdir())


def test_no_archival_journal_seed_or_skip_final_commit(tmp_path):
    old = RecoveryCheckpointJournal(M.epoch_id, M.sha256, J.store_identity_sha256,
                                    schema_version="recovery-checkpoint-journal.v1")
    with pytest.raises(ValueError, match="legacy"):
        gate(tmp_path/"bad", initial_journal_bytes=old.bytes, expected_initial_checkpoint_sha256=old.sha256)
    d = tmp_path/"mb"; s = Store(); g = gate(d)
    for phase in ("source", "intake_committed", "confirmation", "confirmation_committed", "final"):
        finish(g, d, s, phase, ("8"*64,) if phase == "intake_committed" else ())
    with pytest.raises(ValueError): g.checkpoint(source=A, phase="completed", evidence_sha256="d"*64)
    assert s.cas == 5


def test_run_source_pin_and_live_status(tmp_path):
    d = tmp_path/"mb"; cancel = Event(); g = gate(d, expected_source_binding_sha256=A.binding_sha256,
                                                   cancelled=cancel.is_set)
    assert g.expected_source_binding_sha256 == A.binding_sha256 and not g.blocked and g.waiting_phase is None
    with pytest.raises(ValueError, match="run-specific"):
        g.checkpoint(source=replace(A, edition="another"), phase="source", evidence_sha256="e"*64)
    t, ok, bad = begin(g)
    waitfile(request(d, 13))
    assert g.waiting_phase == "source" and not g.blocked
    cancel.set(); t.join(2)
    assert not ok and bad and g.waiting_phase is None and g.blocked


def test_readback_alone_not_a_valid_operator_envelope_and_no_version_before_sequence(tmp_path):
    real = tmp_path/"app"; fake = tmp_path/"op"; fake.mkdir(mode=0o700)
    g = gate(real); store = Store(); t, ok, bad = begin(g); p = waitfile(request(real, 13))
    copy = fake/p.name; copy.write_bytes(p.read_bytes())
    ack = service_checkpoint_request(copy, store=store, fixture_source=A, **PINS)
    (real/ack.name).write_bytes(ack.read_bytes())  # no consumed claim in the app's mailbox slot
    t.join(2)
    assert not ok and bad and g.blocked and g.journal.events == ()
    observed = RecoveryCheckpointJournal.read(store.raw)
    with pytest.raises(ValueError, match="precedes"):
        gate(tmp_path/"bad-start", initial_version=0, initial_journal_bytes=store.raw,
             expected_initial_checkpoint_sha256=observed.sha256)


def reader(d, **kwargs):
    from harness.recovery_checkpoint_mailbox import RecoveryCheckpointReader
    return RecoveryCheckpointReader(d, **(dict(epoch_id=B.epoch_id, expected_manifest_sha256=M.sha256,
        expected_binding_sha256=B.sha256, expected_store_identity_sha256=J.store_identity_sha256,
        expected_source_binding_sha256=A.binding_sha256, initial_version=13, expected_initial_checkpoint_sha256=J.sha256) | kwargs))


def test_evaluator_readonly_chain_exact_evidence_cursor(tmp_path):
    d = tmp_path/"mb"; g = gate(d); s = Store(); rd = reader(d)
    for phase in ("source", "intake_committed", "confirmation", "confirmation_committed", "final", "final_committed", "completed"):
        hashes = ("0"*64, "8"*64) if phase == "intake_committed" else ()
        finish(g, d, s, phase, hashes)
        snap = {p.name:p.read_bytes() for p in d.iterdir()}
        proof = rd.verify(source=A, phase=phase, evidence_sha256="7"*64, observed_content_sha256=hashes)
        assert proof.event_sha256 == g.journal.events[-1].sha256 and proof.store_version == g.current_version
        assert rd.current_version == s.v and rd.checkpoint_sha256 == g.checkpoint_sha256
        assert snap == {p.name:p.read_bytes() for p in d.iterdir()}  # no CAS, no writes
    with pytest.raises((ValueError, FileNotFoundError)): rd.verify(source=A, phase="final", evidence_sha256="7"*64)


@pytest.mark.parametrize("alter", ["phase", "source", "evidence", "hashes", "prior", "version", "binding",
                                   "epoch", "manifest", "store", "abandoned", "claim", "response", "readback"])
def test_evaluator_proof_rejects_wrong_event_cursor_or_operator_bytes(tmp_path, alter):
    d = tmp_path/"mb"; g = gate(d); s = Store(); p = finish(g, d, s)
    kw = {"prior":{"expected_initial_checkpoint_sha256":"3"*64}, "version":{"initial_version":14},
          "binding":{"expected_binding_sha256":"f"*64}, "epoch":{"epoch_id":"f"*32},
          "manifest":{"expected_manifest_sha256":"f"*64}, "store":{"expected_store_identity_sha256":"f"*64}}.get(alter, {})
    rd = reader(d, **kw)
    if alter == "abandoned": next(d.glob("*.claim")).with_suffix(".abandoned").write_text("abandoned")
    if alter == "claim": next(d.glob("*.claim")).write_text("different")
    if alter == "response": next(d.glob("*.response.json")).unlink()
    if alter == "readback":
        dest = next(d.glob("*.response.json")); ack = json.loads(dest.read_bytes()); ack["readback_journal_b64"] = "YmFk"
        dest.write_bytes(json.dumps(ack, sort_keys=True, separators=(",", ":")).encode())
    with pytest.raises((ValueError, FileNotFoundError)):
        rd.verify(source=replace(A, edition="different") if alter=="source" else A,
                  phase="confirmation" if alter=="phase" else "source",
                  evidence_sha256=("d" if alter=="evidence" else "7")*64,
                  observed_content_sha256=("3"*64,) if alter=="hashes" else ())
    with pytest.raises(ValueError, match="already failed"): rd.verify(source=A, phase="source", evidence_sha256="7"*64)
