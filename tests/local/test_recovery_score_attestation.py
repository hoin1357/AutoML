"""Invented metadata only: no source, model, protected rows, connector or score."""
from dataclasses import asdict, replace
import json
import os
import stat
from types import SimpleNamespace

import pytest

from harness._artifact_io import json_bytes, sha256
from harness.recovery_epoch_guard import HistoricalExclusion, RecoveryEpochBinding, RecoveryEpochManifest
from harness.recovery_epoch_journal import RecoveryCheckpointJournal
from harness.recovery_score_attestation import (
    ScoreAttestation, ScoreAttestationScope, ScoreGrant,
    publish_score_attestation, read_score_attestation, verify_score_attestation,
)
from harness.source_intake_reservation import ApprovedSource


def h(name):
    return sha256(name.encode())


M = RecoveryEpochManifest("2"*32, ("1"*32,), 1,
                         (HistoricalExclusion("old", "completed_report", ("old-alias",),
                                              (h("old-content"),), "invented record"),))
B = RecoveryEpochBinding(M.epoch_id, M.sha256, "3"*32, "4"*32, "5"*32, "6"*32,
                         h("invented-build"), h("invented-dependencies"))
S = ApprovedSource("new", "fixture", ("alias",), "https://invented.invalid/meta",
                   h("metadata"), h("schema"))
OTHER = ApprovedSource("other", "fixture", ("different-alias",),
                       "https://invented.invalid/other", h("other-meta"), h("other-schema"))
J = RecoveryCheckpointJournal(M.epoch_id, M.sha256, B.sha256)


def journal(*, phase="confirmation", source=S):
    j = J.next(manifest=M, source=source, phase="source", evidence_sha256=h("intent"))
    j = j.next(manifest=M, source=source, phase="intake_committed",
               evidence_sha256=h("receipt"), observed_content_sha256=(h("invented-body"),))
    if phase == "final":
        c = make(j)
        j = j.next(manifest=M, source=source, phase="confirmation", evidence_sha256=c.evidence_sha256)
        j = j.next(manifest=M, source=source, phase="confirmation_committed", evidence_sha256=h("C"))
    return j


def make(j, *, phase="confirmation", bundle=False):
    scope = ScoreAttestationScope(
        B.epoch_id, B.sha256, M.sha256, B.sha256, len(j.events)+13, j.sha256,
        S.binding_sha256, h("receipt"), h("authority"), h("claim-id"),
    )
    g = ScoreGrant(phase, "accuracy", h("artifact"), h("projection"), h("grant-"+phase),
                   h("C") if phase == "final" else None, h("selection"), h("measurement"))
    stages = (("join",) if bundle else ()) + (
        "outer", "inner", "consultation", "ontology", "search", "decision_1", "decision_2",
    ) + (("prefinal",) if phase == "final" else ())
    return ScoreAttestation(scope, g, tuple((stage, h(stage)) for stage in stages), h("frozen-"+phase))


@pytest.fixture
def private(tmp_path):
    d = tmp_path / "checkpoint"
    d.mkdir(mode=0o700)
    return d


def verify(directory, expected, j, current_version=None):
    return verify_score_attestation(directory, expected=expected, current_journal=j,
                                    current_version=len(j.events)+13 if current_version is None else current_version)


@pytest.mark.parametrize("phase", ["confirmation", "final"])
@pytest.mark.parametrize("bundle", [False, True])
def test_exact_native_spend_and_read_only_metadata(tmp_path, private, phase, bundle):
    from harness.model_lab.app_native_loop_process import _frozen, recovery_score_evidence
    j = journal(phase=phase)
    a = make(j, phase=phase, bundle=bundle)
    r = SimpleNamespace(source=S, receipt_sha256=a.scope.source_receipt_sha256,
                        nested=SimpleNamespace(confirmation_sha256=h("Cbody")),
                        holdout_sha256=h("Fbody"), holdout_alias_digests=(h("aliasbody"),),
                        content_digests={h("Cbody"), h("Fbody"), h("aliasbody")})
    m = {"choice_sha256": h("choice"), "candidate_sha256": h("candidate")}
    authority = SimpleNamespace(authority_sha256=a.scope.authority_sha256)
    g = a.grant.wire
    frozen = _frozen(phase, r, m, g, authority, bundle=bundle)
    a = replace(a, frozen_sha256=sha256(json_bytes(asdict(frozen))))
    assert ScoreGrant.from_wire(g) == a.grant
    assert a.evidence_sha256 == recovery_score_evidence(phase, r, m, g, authority, bundle=bundle)
    p = publish_score_attestation(private, attestation=a)
    assert p.parent == private and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert p.name == f"score-{B.epoch_id}-v{a.scope.expected_version}-{phase}.attestation.json"
    assert p.read_bytes() == a.bytes and ScoreAttestation.read(a.bytes) == a
    assert verify(private, a, j) == a
    assert read_score_attestation(private, expected_scope=a.scope, expected_grant=a.grant,
                                  expected_frozen_sha256=a.frozen_sha256) == a
    assert tuple(private.iterdir()) == (p,)
    # No untyped/raw provenance, path, secret, model bytes or score.
    assert b"invented.invalid" not in a.bytes
    assert b'"score":' not in a.bytes and b'"model_bytes"' not in a.bytes
    assert set(json.loads(a.bytes)) == {"schema_version", "scope", "grant", "ordered_roles",
                                        "frozen_sha256", "evidence_sha256"}


def test_no_replace_even_same_bytes_or_wrong_existing_bytes(private):
    a = make(journal())
    p = publish_score_attestation(private, attestation=a)
    before = p.stat().st_ino, p.read_bytes()
    for attempted in (a, replace(a, frozen_sha256=h("different frozen"))):
        with pytest.raises(FileExistsError):
            publish_score_attestation(private, attestation=attempted)
        assert (p.stat().st_ino, p.read_bytes()) == before
        assert tuple(private.iterdir()) == (p,)


def test_tamper_even_with_fresh_canonical_hash(private):
    j = journal()
    a = make(j)
    p = publish_score_attestation(private, attestation=a)
    mutations = (
        replace(a, scope=replace(a.scope, binding_sha256=h("wrong epoch build"))),
        replace(a, scope=replace(a.scope, claim_id_sha256=h("wrong claim"))),
        replace(a, scope=replace(a.scope, authority_sha256=h("wrong project"))),
        replace(a, scope=replace(a.scope, source_receipt_sha256=h("wrong receipt"))),
        replace(a, scope=replace(a.scope, source_binding_sha256=h("wrong source"))),
        replace(a, grant=replace(a.grant, artifact_sha256=h("wrong artifact"))),
        replace(a, grant=replace(a.grant, selection_sha256=h("wrong selection"))),
        replace(a, grant=replace(a.grant, measurement_sha256=h("wrong measurement"))),
        replace(a, grant=replace(a.grant, grant_sha256=h("wrong grant"))),
        replace(a, frozen_sha256=h("wrong frozen")),
        # Witness changes are not covered by the *existing* spend hash; they
        # are caught only by the independently reconstructed full evidence.
        replace(a, ordered_roles=(*a.ordered_roles[:-1], ("decision_2", h("fabricated evidence")))),
    )
    assert mutations[-1].evidence_sha256 == a.evidence_sha256
    for modified in mutations:
        p.write_bytes(modified.bytes)
        with pytest.raises(ValueError):
            verify(private, a, j)
    p.write_bytes(a.bytes)
    assert verify(private, a, j) == a


def test_stale_head_wrong_family_cross_phase_and_wrong_c_receipt(private):
    c_j = journal()
    c = make(c_j)
    c_file = publish_score_attestation(private, attestation=c)
    f_j = journal(phase="final")
    f = make(f_j, phase="final")
    f_file = publish_score_attestation(private, attestation=f)
    assert verify(private, c, c_j) == c and verify(private, f, f_j) == f
    with pytest.raises(ValueError):
        verify(private, c, c_j, current_version=c.scope.expected_version+1)
    with pytest.raises(ValueError):
        verify(private, c, f_j)
    with pytest.raises(ValueError):
        verify(private, f, c_j)
    with pytest.raises(ValueError):
        verify(private, c, journal(source=OTHER))
    # An internally valid attestation using the *different* committed C digest
    # cannot buy a final checkpoint against the independently pinned head.
    bad_f = replace(f, grant=replace(f.grant, previous_receipt_sha256=h("not C")))
    f_file.write_bytes(bad_f.bytes)
    with pytest.raises(ValueError):
        verify(private, bad_f, f_j)
    f_file.write_bytes(c_file.read_bytes())
    with pytest.raises(ValueError):
        verify(private, f, f_j)


@pytest.mark.parametrize("mutation", [
    "unknown", "duplicate", "trailing", "bool-version", "metric", "hash",
    "wrong-spend", "role-order", "role-repeat", "missing-role", "with-payload",
    "with-prefinal", "C-with-prior",
])
def test_strict_decode(mutation):
    a = make(journal())
    d = json.loads(a.bytes)
    if mutation == "duplicate":
        raw = a.bytes[:-1] + b',"schema_version":"native-loop-recovery-score-attestation.v1"}'
    elif mutation == "trailing":
        raw = a.bytes + b"\n"
    else:
        if mutation == "unknown": d["scope"]["external_payload"] = "forbidden"
        elif mutation == "bool-version": d["scope"]["expected_version"] = True
        elif mutation == "metric": d["grant"]["metric"] = ["accuracy"]
        elif mutation == "hash": d["grant"]["artifact_sha256"] = "http://invented.invalid/token"
        elif mutation == "wrong-spend": d["evidence_sha256"] = h("wrong")
        elif mutation == "role-order": d["ordered_roles"][0], d["ordered_roles"][1] = d["ordered_roles"][1], d["ordered_roles"][0]
        elif mutation == "role-repeat": d["ordered_roles"][1][1] = d["ordered_roles"][0][1]
        elif mutation == "missing-role": d["ordered_roles"].pop(2)
        elif mutation == "with-payload": d["ordered_roles"][0].append({"text": "forbidden"})
        elif mutation == "with-prefinal": d["ordered_roles"].append(["prefinal", h("extra")])
        elif mutation == "C-with-prior": d["grant"]["previous_receipt_sha256"] = h("C")
        raw = json_bytes(d)
    with pytest.raises(ValueError):
        ScoreAttestation.read(raw)


def test_file_and_directory_privacy_no_symlink_or_hardlink(tmp_path, private):
    j = journal()
    a = make(j)
    p = publish_score_attestation(private, attestation=a)
    p.chmod(0o644)
    with pytest.raises(ValueError):
        verify(private, a, j)
    p.chmod(0o600)
    link = private/"hard-link"
    os.link(p, link)
    with pytest.raises(ValueError):
        verify(private, a, j)
    link.unlink()
    p.rename(link)
    p.symlink_to(link)
    with pytest.raises(ValueError):
        verify(private, a, j)
    with pytest.raises(FileExistsError):
        publish_score_attestation(private, attestation=a)
    assert p.is_symlink() and link.read_bytes() == a.bytes
    p.unlink()
    link.rename(p)
    alias = tmp_path/"aliased-directory"
    alias.symlink_to(private, target_is_directory=True)
    with pytest.raises(ValueError):
        verify(alias, a, j)
    private.chmod(0o750)
    with pytest.raises(ValueError):
        verify(private, a, j)


def test_missing_oversized_and_no_creation_by_verifier(tmp_path, private):
    a, j = make(journal()), journal()
    missing = tmp_path/"not-created"
    with pytest.raises(ValueError):
        verify(missing, a, j)
    assert not missing.exists()
    with pytest.raises(ValueError):
        verify(private, a, j)
    assert not tuple(private.iterdir())
    p = publish_score_attestation(private, attestation=a)
    p.write_bytes(b" " * 8193)
    with pytest.raises(ValueError):
        verify(private, a, j)
